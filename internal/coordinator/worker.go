package coordinator

import (
	"context"
	"errors"
	"io"
	"log"
	"net"
	"strings"

	"github.com/jackc/pgx/v5/pgconn"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"thinkscale/internal/ledger"
	workerpb "thinkscale/thinkscale/rpc"
)

type WorkerServer struct {
	workerpb.UnimplementedWorkerProtocolServer
	Store *ledger.Store
}

func (s *WorkerServer) ClaimWork(ctx context.Context, request *workerpb.ClaimRequest) (*workerpb.ClaimResponse, error) {
	job, err := s.Store.ClaimWork(ctx, request.GetWorkerId(), request.GetWorkload(), request.GetModel(), request.GetBackend())
	if err != nil {
		return nil, workerError(err)
	}
	if job == nil {
		return &workerpb.ClaimResponse{}, nil
	}
	work := &workerpb.Work{
		Lease:   &workerpb.Lease{JobId: job.JobID, Generation: job.Generation, WorkerId: job.Worker},
		BatchId: job.BatchID, TaskId: job.TaskID, AttemptNumber: uint32(job.AttemptNumber),
		TaskJson: job.TaskJSON, GenerationLimit: uint32(job.GenerationLimit),
	}
	if job.AttemptID != nil {
		work.AttemptId = *job.AttemptID
	}
	switch job.Kind {
	case "prepare":
		work.Phase = &workerpb.Work_Prepare{Prepare: &workerpb.Prepare{PreviousOutcome: job.PreviousOutcome, Feedback: job.Feedback}}
	case "inference":
		work.Phase = &workerpb.Work_Inference{Inference: &workerpb.Inference{}}
	case "verify":
		if job.Candidate == nil {
			return nil, workerError(errors.New("verification job has no persisted candidate"))
		}
		work.Phase = &workerpb.Work_Verify{Verify: &workerpb.Verify{Candidate: *job.Candidate}}
	default:
		return nil, workerError(errors.New("unknown worker job kind"))
	}
	return &workerpb.ClaimResponse{Work: work}, nil
}

func (s *WorkerServer) Heartbeat(ctx context.Context, lease *workerpb.Lease) (*workerpb.Acknowledgment, error) {
	return &workerpb.Acknowledgment{}, workerError(s.Store.Heartbeat(ctx, workerLease(lease)))
}

func (s *WorkerServer) BeginInference(ctx context.Context, lease *workerpb.Lease) (*workerpb.DispatchGrant, error) {
	request, err := s.Store.BeginInference(ctx, workerLease(lease))
	if err != nil {
		return nil, workerError(err)
	}
	if request == nil {
		return &workerpb.DispatchGrant{}, nil
	}
	return &workerpb.DispatchGrant{Granted: true, Request: &workerpb.PreparedRequest{
		Model: request.Model, TokenIds: request.TokenIDs, GenerationLimit: request.GenerationLimit, Seed: request.Seed,
	}}, nil
}

func (s *WorkerServer) CompleteWork(ctx context.Context, request *workerpb.Completion) (*workerpb.Acknowledgment, error) {
	var result ledger.Completion
	switch body := request.GetResult().(type) {
	case *workerpb.Completion_Prepared:
		result.Prepared = &ledger.PreparedRequest{
			Model: body.Prepared.GetModel(), TokenIDs: body.Prepared.GetTokenIds(),
			GenerationLimit: body.Prepared.GetGenerationLimit(), Seed: body.Prepared.GetSeed(),
		}
	case *workerpb.Completion_Candidate:
		result.Candidate = &body.Candidate
	case *workerpb.Completion_Verification:
		result.Verdict = &ledger.Verdict{Outcome: body.Verification.GetOutcome(), Feedback: body.Verification.GetFeedback()}
	default:
		return nil, workerError(ledger.ErrInvalid)
	}
	return &workerpb.Acknowledgment{}, workerError(s.Store.CompleteWork(ctx, workerLease(request.GetLease()), result))
}

func (s *WorkerServer) ReportUsage(ctx context.Context, request *workerpb.UsageReceipt) (*workerpb.Acknowledgment, error) {
	return &workerpb.Acknowledgment{}, workerError(s.Store.ReportUsage(ctx, workerLease(request.GetDispatchLease()),
		request.GetInputTokens(), request.GetGeneratedTokens(), request.GetBackendContractViolation()))
}

func workerLease(lease *workerpb.Lease) ledger.Lease {
	return ledger.Lease{JobID: lease.GetJobId(), Worker: lease.GetWorkerId(), Generation: lease.GetGeneration()}
}

func workerError(err error) error {
	switch {
	case err == nil:
		return nil
	case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
		return status.FromContextError(err).Err()
	case errors.Is(err, ledger.ErrInvalid):
		return status.Error(codes.InvalidArgument, err.Error())
	case errors.Is(err, ledger.ErrNotFound):
		return status.Error(codes.NotFound, err.Error())
	case errors.Is(err, ledger.ErrStaleLease), errors.Is(err, ledger.ErrConflict), errors.Is(err, ledger.ErrBackendUsage):
		return status.Error(codes.FailedPrecondition, err.Error())
	case databaseUnavailable(err):
		return status.Error(codes.Unavailable, "ledger connection unavailable")
	default:
		log.Printf("worker protocol: %v", err)
		return status.Error(codes.Internal, "ledger operation failed")
	}
}

func databaseUnavailable(err error) bool {
	var connectionError *pgconn.ConnectError
	var networkError *net.OpError
	if errors.As(err, &connectionError) || errors.As(err, &networkError) ||
		errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) || errors.Is(err, pgconn.ErrConnClosed) {
		return true
	}
	var serverError *pgconn.PgError
	if !errors.As(err, &serverError) {
		return false
	}
	switch serverError.Code {
	case "57P01", "57P02", "57P03":
		return true
	default:
		return strings.HasPrefix(serverError.Code, "08")
	}
}
