package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"
	"github.com/twmb/franz-go/pkg/kgo"
	"github.com/twmb/franz-go/pkg/kmsg"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"thinkscale/internal/eventstream"
	"thinkscale/internal/ledger"
	workerpb "thinkscale/thinkscale/rpc"
)

func TestBatchBackendIsPartOfDispatchRoute(t *testing.T) {
	database, _, _ := testDatabase(t)
	coordinator := startCoordinator(t, database)
	api := connectWorker(t, coordinator)
	spec := ledger.BatchSpec{ID: "vllm-route", Policy: "round_robin", TokenCap: 1000,
		Workload: workerWorkload, Model: workerModel, GenerationLimit: 500, MaxAttempts: 1,
		Backend: "vllm", Tasks: []ledger.TaskSpec{{ID: "task", Input: json.RawMessage(`{}`)}}}
	requireResponse(t, coordinator.request(http.MethodPost, "/batches", spec), http.StatusCreated, nil)
	spec.Backend = "mlx"
	requireResponse(t, coordinator.request(http.MethodPost, "/batches", spec), http.StatusConflict, nil)
	for _, backend := range []string{"", "mlx"} {
		response, err := api.ClaimWork(t.Context(), &workerpb.ClaimRequest{
			WorkerId: "native-worker", Workload: workerWorkload, Model: workerModel, Backend: backend,
		})
		if err != nil || response.GetWork() != nil {
			t.Fatalf("an MLX worker could claim a vLLM batch: %v, %v", response, err)
		}
	}
	response, err := api.ClaimWork(t.Context(), &workerpb.ClaimRequest{
		WorkerId: "vllm-worker", Workload: workerWorkload, Model: workerModel, Backend: "vllm",
	})
	if err != nil || response.GetWork().GetBatchId() != spec.ID {
		t.Fatalf("the vLLM worker did not receive the matching job: %v, %v", response, err)
	}
}

func TestBackendContractFaultBlocksEvenWhenCountsAreWithinBound(t *testing.T) {
	database, _, _ := testDatabase(t)
	coordinator := startCoordinator(t, database)
	api := connectWorker(t, coordinator)
	createWorkerBatch(t, coordinator, 20, 1, "task")
	recordPreparation(t, api, claim(t, api, "worker", "prepare"))
	inference := claim(t, api, "worker", "inference")
	grantInference(t, api, inference)
	receipt := usage(inference.Lease, 2)
	receipt.BackendContractViolation = true
	if _, err := api.ReportUsage(t.Context(), receipt); status.Code(err) != codes.FailedPrecondition {
		t.Fatalf("a mismatched token sequence was accepted: %v", err)
	}
	state := snapshot(t, coordinator, "worker-batch")
	if state.State != "blocked" || state.ReservedTokens != 11 || len(state.Attempts) != 1 ||
		!state.Attempts[0].AccountingFault || countEvents(state, "backend_usage_violation") != 1 {
		t.Fatalf("contract fault did not quarantine the batch: %+v", state)
	}
}

func TestOutboxEntryRollsBackWithAdmissionCommit(t *testing.T) {
	database, _, _ := testDatabase(t)
	coordinator := startCoordinator(t, database)
	createBatch(t, coordinator, "outbox-rollback", "task")
	pool, err := pgxpool.New(t.Context(), database)
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	_, err = pool.Exec(t.Context(), `
		CREATE FUNCTION reject_test_admission() RETURNS trigger LANGUAGE plpgsql AS $$
		BEGIN
			RAISE EXCEPTION 'injected deferred admission failure';
		END $$;
		CREATE CONSTRAINT TRIGGER fail_admission_at_commit AFTER INSERT ON events
			DEFERRABLE INITIALLY DEFERRED FOR EACH ROW
			WHEN (NEW.kind = 'attempt_reserved') EXECUTE FUNCTION reject_test_admission();
	`)
	if err != nil {
		t.Fatal(err)
	}
	requireResponse(t, coordinator.request(http.MethodPost, "/batches/outbox-rollback/attempts", reservation("task", 600)),
		http.StatusInternalServerError, nil)
	var pending int
	if err := pool.QueryRow(t.Context(), "SELECT count(*) FROM event_outbox").Scan(&pending); err != nil || pending != 1 {
		t.Fatalf("uncommitted reservation leaked into the outbox: %d rows, %v", pending, err)
	}
	state := snapshot(t, coordinator, "outbox-rollback")
	if state.ReservedTokens != 0 || len(state.Jobs) != 0 || len(state.Events) != 1 {
		t.Fatalf("deferred failure left a partial admission: %+v", state)
	}
}

func TestKafkaAckCrashRedeliversOneLogicalTrace(t *testing.T) {
	brokers := os.Getenv("THINKSCALE_TEST_KAFKA_BROKERS")
	if brokers == "" {
		t.Skip("set THINKSCALE_TEST_KAFKA_BROKERS to exercise a real broker")
	}
	database, _, schema := testDatabase(t)
	coordinator := startCoordinator(t, database)
	ctx, cancel := context.WithTimeout(t.Context(), 45*time.Second)
	defer cancel()
	client := kafkaClient(t, brokers)
	topic := kafkaTestTopic(t, ctx, client, schema)
	pool, err := pgxpool.New(ctx, database)
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	store := eventstream.Store{DB: pool}
	batch := "kafka-crash"
	createBatch(t, coordinator, batch, "task")
	requireResponse(t, coordinator.request(http.MethodPost, "/batches/"+batch+"/attempts", reservation("task", 600)),
		http.StatusCreated, nil)

	cmd := exec.Command(os.Args[0], "-test.run=^TestKafkaAckChild$")
	cmd.Env = append(os.Environ(), "THINKSCALE_TEST_RELAY_CHILD_DB="+database,
		"THINKSCALE_TEST_RELAY_CHILD_TOPIC="+topic, "THINKSCALE_TEST_KAFKA_BROKERS="+brokers)
	cmd.Stderr = os.Stderr
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { killProcess(cmd) })
	ack := make(chan string, 1)
	go func() {
		scan := bufio.NewScanner(stdout)
		scan.Scan()
		ack <- scan.Text()
	}()
	var eventID string
	select {
	case line := <-ack:
		eventID = strings.TrimPrefix(line, "ack ")
		if eventID == line || len(eventID) != 36 {
			t.Fatalf("relay exited before broker acknowledgement: %s", line)
		}
	case <-ctx.Done():
		t.Fatal("timed out waiting for the broker acknowledgement")
	}
	killProcess(cmd)
	var pending int
	if err := pool.QueryRow(ctx, "SELECT count(*) FROM event_outbox WHERE published_at IS NULL").Scan(&pending); err != nil || pending != 2 {
		t.Fatalf("a broker ack without a database commit lost pending events: %d, %v", pending, err)
	}
	publish := eventstream.KafkaPublisher(client, topic)
	for i := 0; i < 2; i++ {
		sent, err := store.RelayOne(ctx, publish)
		if err != nil || !sent {
			t.Fatalf("replacement relay did not drain event %d: %v", i, err)
		}
	}

	reader := kafkaClient(t, brokers, kgo.ConsumePartitions(map[string]map[int32]kgo.Offset{
		topic: {0: kgo.NewOffset().AtStart()},
	}))
	var received []string
	for len(received) < 3 && ctx.Err() == nil {
		fetch := reader.PollRecords(ctx, 3-len(received))
		if err := fetch.Err(); err != nil {
			t.Fatal(err)
		}
		for _, record := range fetch.Records() {
			var event eventstream.Event
			if err := json.Unmarshal(record.Value, &event); err != nil {
				t.Fatal(err)
			}
			received = append(received, event.ID)
			if err := store.Save(ctx, string(record.Key), record.Value); err != nil {
				t.Fatal(err)
			}
		}
	}
	if len(received) != 3 || received[0] != eventID || received[1] != eventID || received[2] == eventID {
		t.Fatalf("expected two deliveries of the acknowledged event followed by the next event, got %v", received)
	}
	var exported bytes.Buffer
	if err := store.Export(ctx, batch, &exported); err != nil {
		t.Fatal(err)
	}
	lines := bytes.Split(bytes.TrimSpace(exported.Bytes()), []byte("\n"))
	if len(lines) != 2 || !bytes.Contains(lines[0], []byte(eventID)) {
		t.Fatalf("expected exactly two ordered trace records, got %s", &exported)
	}
	t.Log("SIGKILL after the real broker ack produced 3 Kafka deliveries and 2 logical trace records")
}

func TestKafkaAckChild(t *testing.T) {
	topic := os.Getenv("THINKSCALE_TEST_RELAY_CHILD_TOPIC")
	if topic == "" {
		return
	}
	ctx, cancel := context.WithTimeout(t.Context(), 35*time.Second)
	defer cancel()
	pool, err := pgxpool.New(ctx, os.Getenv("THINKSCALE_TEST_RELAY_CHILD_DB"))
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	client := kafkaClient(t, os.Getenv("THINKSCALE_TEST_KAFKA_BROKERS"))
	publish := eventstream.KafkaPublisher(client, topic)
	store := eventstream.Store{DB: pool}
	_, err = store.RelayOne(ctx, func(ctx context.Context, batchID string, event eventstream.Event) error {
		if err := publish(ctx, batchID, event); err != nil {
			return err
		}
		os.Stdout.WriteString("ack " + event.ID + "\n")
		<-ctx.Done()
		return ctx.Err()
	})
	t.Fatalf("fault test failed to stop the child before outbox commit: %v", err)
}

func kafkaClient(t *testing.T, brokers string, options ...kgo.Opt) *kgo.Client {
	t.Helper()
	client, err := kgo.NewClient(append(options, kgo.SeedBrokers(strings.Split(brokers, ",")...),
		kgo.RecordDeliveryTimeout(10*time.Second))...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(client.Close)
	return client
}

func kafkaTestTopic(t *testing.T, ctx context.Context, client *kgo.Client, id string) string {
	t.Helper()
	topic := "thinkscale-test-" + id
	req := kmsg.NewPtrCreateTopicsRequest()
	req.Topics = []kmsg.CreateTopicsRequestTopic{{Topic: topic, NumPartitions: 1, ReplicationFactor: 1}}
	response, err := req.RequestWith(ctx, client)
	if err != nil || len(response.Topics) != 1 || response.Topics[0].ErrorCode != 0 {
		t.Fatalf("create Kafka integration test topic: %v, %v", response, err)
	}
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		req := kmsg.NewPtrDeleteTopicsRequest()
		req.TopicNames = []string{topic}
		req.RequestWith(ctx, client)
	})
	return topic
}
