import unittest
from contextlib import nullcontext
from threading import Event
from unittest.mock import Mock, call, patch

import grpc

from thinkscale.rpc import worker_pb2 as pb
from thinkscale.worker import Worker


class LostReply(grpc.RpcError):
    def code(self):
        return grpc.StatusCode.UNAVAILABLE


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.backend = Mock()
        self.verify = Mock()
        self.stub = Mock()
        self.worker = Worker(
            "unused", worker_id="worker", workload="math", model="test-model",
            backend=self.backend, build_request=Mock(), verify=self.verify,
        )
        self.lease = pb.Lease(job_id=1, generation=1, worker_id="worker")
        self.inference = pb.Work(
            lease=self.lease, generation_limit=4, inference=pb.Inference(),
        )

    def test_lost_grant_cannot_trigger_inference_or_another_grant_request(self):
        self.stub.BeginInference.side_effect = LostReply()
        with self.assertRaises(LostReply):
            self.worker._execute(self.stub, self.inference)
        self.stub.BeginInference.assert_called_once()
        self.backend.generate.assert_not_called()
        self.stub.ReportUsage.assert_not_called()
        self.stub.CompleteWork.assert_not_called()

    def test_denied_grant_cannot_trigger_inference(self):
        self.stub.BeginInference.return_value = pb.DispatchGrant()
        self.worker._execute(self.stub, self.inference)
        self.backend.generate.assert_not_called()
        self.stub.ReportUsage.assert_not_called()
        self.stub.CompleteWork.assert_not_called()

    def test_receipt_and_result_retries_do_not_repeat_generation(self):
        self.stub.BeginInference.return_value = pb.DispatchGrant(
            granted=True,
            request=pb.PreparedRequest(model="test-model", token_ids=[7, 0, 9], generation_limit=4, seed=18),
        )
        self.backend.generate.return_value = {"input_tokens": 3, "generated_tokens": 2, "candidate": ""}
        self.stub.ReportUsage.side_effect = [LostReply(), None]
        self.stub.CompleteWork.side_effect = [LostReply(), None]

        self.worker._execute(self.stub, self.inference)

        self.stub.BeginInference.assert_called_once()
        self.backend.generate.assert_called_once_with([7, 0, 9], 4, 18)
        sent = pb.UsageReceipt(dispatch_lease=self.lease, input_tokens=3, generated_tokens=2)
        completed = pb.Completion(lease=self.lease, candidate="")
        self.assertEqual(self.stub.ReportUsage.call_args_list, [call(sent, timeout=5)] * 2)
        self.assertEqual(self.stub.CompleteWork.call_args_list, [call(completed, timeout=5)] * 2)

    def test_lease_loss_during_inference_still_reports_usage(self):
        lost = Event()
        self.stub.BeginInference.return_value = pb.DispatchGrant(
            granted=True,
            request=pb.PreparedRequest(model="test-model", token_ids=[7, 0, 9], generation_limit=4),
        )

        def finish_inference(*_):
            lost.set()
            return {"input_tokens": 3, "generated_tokens": 2, "candidate": "4"}

        self.backend.generate.side_effect = finish_inference
        with patch("thinkscale.worker.heartbeat", return_value=nullcontext(lost)):
            self.worker._execute(self.stub, self.inference)

        receipt = pb.UsageReceipt(dispatch_lease=self.lease, input_tokens=3, generated_tokens=2)
        self.stub.ReportUsage.assert_called_once_with(receipt, timeout=5)
        self.stub.CompleteWork.assert_not_called()

    def test_verifier_retry_uses_the_same_candidate(self):
        self.verify.side_effect = [("verifier_error", "timeout"), ("pass", "")]
        work = pb.Work(lease=self.lease, task_json=b'{"problem":"2 + 2"}', verify=pb.Verify(candidate="4"))

        self.worker._execute(self.stub, work)

        self.assertEqual(self.verify.call_args_list, [call({"problem": "2 + 2"}, "4")] * 2)
        self.stub.BeginInference.assert_not_called()
        self.backend.generate.assert_not_called()
        result = pb.Completion(lease=self.lease, verification=pb.Verification(outcome="pass"))
        self.stub.CompleteWork.assert_called_once_with(result, timeout=5)
