package eventstream

import (
	"context"
	"encoding/json"
	"errors"
	"log"
	"time"

	"github.com/twmb/franz-go/pkg/kgo"
)

const Topic = "thinkscale.execution.v1"

func KafkaPublisher(client *kgo.Client, topic string) Publish {
	return func(ctx context.Context, batchID string, event Event) error {
		value, err := json.Marshal(event)
		if err != nil {
			return err
		}
		attempt, cancel := context.WithTimeout(ctx, 5*time.Second)
		defer cancel()
		return client.ProduceSync(attempt, &kgo.Record{Topic: topic, Key: []byte(batchID), Value: value}).FirstErr()
	}
}

func RunRelay(ctx context.Context, store Store, publish Publish) {
	for ctx.Err() == nil {
		deadline, cancel := context.WithTimeout(ctx, 8*time.Second)
		sent, err := store.RelayOne(deadline, publish)
		cancel()
		if err != nil && ctx.Err() == nil {
			log.Printf("event relay: %v", err)
		}
		if !sent {
			select {
			case <-ctx.Done():
			case <-time.After(time.Second):
			}
		}
	}
}

func RunConsumer(ctx context.Context, client *kgo.Client, store Store) error {
	for ctx.Err() == nil {
		fetches := client.PollRecords(ctx, 64)
		records := fetches.Records()
		for _, problem := range fetches.Errors() {
			if !errors.Is(problem.Err, context.Canceled) && ctx.Err() == nil {
				log.Printf("trace consumer fetch: %v", problem.Err)
			}
		}
		for _, record := range records {
			if err := store.Save(ctx, string(record.Key), record.Value); err != nil {
				client.AllowRebalance()
				if ctx.Err() != nil {
					return nil
				}
				return err
			}
		}
		if len(records) != 0 {
			commitCtx, cancel := context.WithTimeout(ctx, 8*time.Second)
			err := client.CommitRecords(commitCtx, records...)
			cancel()
			if err != nil && ctx.Err() == nil {
				log.Printf("trace consumer offset commit: %v", err)
			}
		}
		client.AllowRebalance()
	}
	return nil
}
