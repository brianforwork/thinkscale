package main

import (
	"context"
	"io"
	"net"
	"net/http"
	"net/url"
	"sync"
	"testing"
	"time"

	"google.golang.org/grpc/codes"
)

func TestDispatchWaitsForPostgreSQLConnection(t *testing.T) {
	database, _, _ := testDatabase(t)
	gate := newDatabaseGate(t, database)
	process := startCoordinator(t, gate.url)
	observer := startCoordinator(t, database)
	worker := connectWorker(t, process)
	createWorkerBatch(t, process, 11, 1, "a")
	recordPreparation(t, worker, claim(t, worker, "worker", "prepare"))
	inference := claim(t, worker, "worker", "inference")

	gate.setOnline(false)
	ctx, finish := context.WithTimeout(t.Context(), 5*time.Second)
	defer finish()
	response, err := worker.BeginInference(ctx, inference.Lease)
	requireCode(t, err, codes.Unavailable)
	if response != nil {
		t.Fatalf("database outage returned a grant response: %v", response)
	}
	requireResponse(t, process.request(http.MethodGet, "/batches/worker-batch", nil), http.StatusServiceUnavailable, nil)
	isolated := checkedSnapshot(t, observer)
	if isolated.ReservedTokens != 11 || countEvents(isolated, "dispatch_granted") != 0 {
		t.Fatalf("interrupted coordinator changed durable grant state: %+v", isolated)
	}

	gate.setOnline(true)
	grantInference(t, worker, inference)
	sendUsage(t, worker, inference.Lease, 2)
	complete(t, worker, candidate(inference.Lease, "4"))
	complete(t, worker, verdict(claim(t, worker, "worker", "verify").Lease, "pass"))
	restored := checkedSnapshot(t, observer)
	if restored.ConfirmedTokens != 5 || restored.ReservedTokens != 0 || countEvents(restored, "dispatch_granted") != 1 {
		t.Fatalf("connection recovery did not preserve one grant and one charge: %+v", restored)
	}
}

type databaseGate struct {
	url     string
	mu      sync.Mutex
	online  bool
	sockets map[net.Conn]net.Conn
}

func newDatabaseGate(t *testing.T, database string) *databaseGate {
	t.Helper()
	upstream, err := url.Parse(database)
	if err != nil {
		t.Fatal(err)
	}
	port := upstream.Port()
	if port == "" {
		port = "5432"
	}
	target := net.JoinHostPort(upstream.Hostname(), port)
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	upstream.Host = listener.Addr().String()
	gate := &databaseGate{url: upstream.String(), online: true, sockets: make(map[net.Conn]net.Conn)}
	t.Cleanup(func() {
		listener.Close()
		gate.setOnline(false)
	})
	go func() {
		for {
			in, err := listener.Accept()
			if err != nil {
				return
			}
			go gate.forward(in, target)
		}
	}()
	return gate
}

func (g *databaseGate) setOnline(online bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.online = online
	if !online {
		for in, out := range g.sockets {
			in.Close()
			out.Close()
		}
	}
}

func (g *databaseGate) forward(in net.Conn, target string) {
	defer in.Close()
	g.mu.Lock()
	if !g.online {
		g.mu.Unlock()
		return
	}
	out, err := net.DialTimeout("tcp", target, time.Second)
	if err != nil {
		g.mu.Unlock()
		return
	}
	g.sockets[in] = out
	g.mu.Unlock()
	defer func() {
		out.Close()
		g.mu.Lock()
		delete(g.sockets, in)
		g.mu.Unlock()
	}()
	go func() {
		io.Copy(out, in)
		out.Close()
	}()
	io.Copy(in, out)
}
