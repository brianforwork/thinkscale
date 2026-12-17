ALTER TABLE attempts
    DROP CONSTRAINT attempts_accounting_state_check,
    ADD CHECK (accounting_state IN ('reserved', 'conservative', 'confirmed', 'released')),
    ADD CHECK (accounting_state <> 'released' OR dispatch_worker IS NULL);

CREATE INDEX jobs_expired_inference ON jobs (batch_id, lease_until)
    WHERE kind = 'inference' AND state = 'leased';
