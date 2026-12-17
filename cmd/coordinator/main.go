package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"google.golang.org/grpc"

	"thinkscale/internal/coordinator"
	"thinkscale/internal/ledger"
	"thinkscale/internal/observe"
	workerpb "thinkscale/thinkscale/rpc"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	address := os.Getenv("THINKSCALE_HTTP_ADDR")
	if address == "" {
		address = "127.0.0.1:8080"
	}
	grpcAddress := os.Getenv("THINKSCALE_GRPC_ADDR")
	if grpcAddress == "" {
		grpcAddress = "127.0.0.1:50051"
	}
	if err := run(ctx, address, grpcAddress, os.Getenv("DATABASE_URL")); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context, address, grpcAddress, databaseURL string) error {
	if databaseURL == "" {
		return errors.New("DATABASE_URL is required")
	}
	startup, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	shutdownTracing, err := observe.SetupTracing(startup)
	if err != nil {
		return fmt.Errorf("configure tracing: %w", err)
	}
	defer func() {
		flush, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if err := shutdownTracing(flush); err != nil {
			log.Printf("flush telemetry: %v", err)
		}
	}()
	store, err := ledger.Open(startup, databaseURL, os.Getenv("THINKSCALE_SCHEDULER_BUNDLE"))
	if err != nil {
		return fmt.Errorf("connect to PostgreSQL: %w", err)
	}
	defer store.Close()
	if err := store.Migrate(startup); err != nil {
		return fmt.Errorf("migrate ledger: %w", err)
	}
	cancel()
	listener, err := net.Listen("tcp", address)
	if err != nil {
		return err
	}
	defer listener.Close()
	workerListener, err := net.Listen("tcp", grpcAddress)
	if err != nil {
		return err
	}
	defer workerListener.Close()
	server := &http.Server{
		Handler:           coordinator.Handler(store),
		ReadTimeout:       10 * time.Second,
		ReadHeaderTimeout: 5 * time.Second,
		WriteTimeout:      15 * time.Second,
	}
	defer server.Close()
	workers := grpc.NewServer()
	workerpb.RegisterWorkerProtocolServer(workers, &coordinator.WorkerServer{Store: store})
	defer workers.Stop()
	recoveryCtx, stopRecovery := context.WithCancel(ctx)
	recoveryDone := make(chan struct{})
	go func() {
		defer close(recoveryDone)
		runRecovery(recoveryCtx, store)
	}()
	defer func() {
		stopRecovery()
		<-recoveryDone
	}()
	served := make(chan error, 2)
	go func() { served <- server.Serve(listener) }()
	go func() { served <- workers.Serve(workerListener) }()
	fmt.Printf("listening http://%s\n", listener.Addr())
	fmt.Printf("grpc %s\n", workerListener.Addr())
	select {
	case err := <-served:
		return err
	case <-ctx.Done():
		shutdown, finish := context.WithTimeout(context.Background(), 5*time.Second)
		defer finish()
		return server.Shutdown(shutdown)
	}
}

func runRecovery(ctx context.Context, store *ledger.Store) {
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()
	for {
		sweep, cancel := context.WithTimeout(ctx, 5*time.Second)
		for range 64 {
			reconciled, err := store.ReconcileExpired(sweep)
			if err != nil && ctx.Err() == nil {
				log.Printf("reconcile expired inference: %v", err)
			}
			if err != nil || !reconciled {
				break
			}
		}
		cancel()
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}
	}
}
