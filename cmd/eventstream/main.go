package main

import (
	"context"
	"errors"
	"flag"
	"log"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"
	"github.com/twmb/franz-go/pkg/kgo"

	"thinkscale/internal/eventstream"
)

func main() {
	mode := flag.String("mode", "", "relay, consume, or export")
	topic := flag.String("topic", eventstream.Topic, "Kafka topic")
	group := flag.String("group", "thinkscale-traces-v1", "Kafka group for the trace consumer")
	batch := flag.String("batch", "", "Only export events for this batch")
	flag.Parse()
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if err := run(ctx, *mode, *topic, *group, *batch); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context, mode, topic, group, batch string) error {
	if mode != "relay" && mode != "consume" && mode != "export" {
		return errors.New("select -mode relay, consume, or export")
	}
	dsn := os.Getenv("DATABASE_URL")
	if dsn == "" {
		return errors.New("DATABASE_URL is required")
	}
	db, err := pgxpool.New(ctx, dsn)
	if err != nil {
		return err
	}
	defer db.Close()
	store := eventstream.Store{DB: db}
	if mode == "export" {
		return store.Export(ctx, batch, os.Stdout)
	}
	seeds := strings.FieldsFunc(os.Getenv("KAFKA_BROKERS"), func(r rune) bool { return r == ',' || r == ' ' })
	if len(seeds) == 0 {
		return errors.New("KAFKA_BROKERS is required")
	}
	options := []kgo.Opt{kgo.SeedBrokers(seeds...)}
	if mode == "relay" {
		// Stable event IDs handle duplicates across relay processes. Let the
		// client fail a timed-out write so an outage releases the database lock.
		options = append(options, kgo.RequiredAcks(kgo.AllISRAcks()), kgo.DisableIdempotentWrite(),
			kgo.MaxProduceRequestsInflightPerBroker(1), kgo.RecordRetries(2), kgo.RecordDeliveryTimeout(5*time.Second))
	} else {
		options = append(options, kgo.ConsumeTopics(topic), kgo.ConsumerGroup(group), kgo.DisableAutoCommit(),
			kgo.BlockRebalanceOnPoll(), kgo.ConsumeResetOffset(kgo.NewOffset().AtStart()))
	}
	client, err := kgo.NewClient(options...)
	if err != nil {
		return err
	}
	defer client.CloseAllowingRebalance()
	if mode == "relay" {
		eventstream.RunRelay(ctx, store, eventstream.KafkaPublisher(client, topic))
		return nil
	}
	return eventstream.RunConsumer(ctx, client, store)
}
