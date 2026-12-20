-- Owner migration after step11.sql. No change to the serving model.
CREATE TABLE IF NOT EXISTS public.pilot_validation (
    round_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    cutoff timestamptz NOT NULL,
    frozen_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    frozen jsonb NOT NULL,
    snapshot_hash text NOT NULL,
    decided_at timestamptz,
    verdict jsonb,
    CHECK ((decided_at IS NULL) = (verdict IS NULL))
);
CREATE UNIQUE INDEX IF NOT EXISTS one_pending_round ON public.pilot_validation ((true))
    WHERE decided_at IS NULL;
REVOKE ALL ON public.pilot_validation FROM PUBLIC, pilot_reader, pilot_writer;
ALTER TABLE public.pilot_invites ADD COLUMN IF NOT EXISTS validation_round bigint
    REFERENCES public.pilot_validation;

CREATE OR REPLACE FUNCTION public.pilot_assign(token text, device boolean)
RETURNS TABLE(assigned text, cohort text)
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE pending bigint;
BEGIN
    PERFORM pg_advisory_xact_lock(230511);
    IF NOT device THEN
        SELECT round_id INTO pending FROM public.pilot_validation WHERE decided_at IS NULL;
    END IF;
    cohort := CASE WHEN device THEN 'test' WHEN pending IS NULL THEN 'development' ELSE 'evaluation' END;
    assigned := public.pilot_issue(token,cohort);
    IF NOT device THEN
        UPDATE public.pilot_invites SET validation_round=pending, issued_at=clock_timestamp()
        WHERE token_hash=token;
    END IF;
    RETURN NEXT;
END $$;
REVOKE ALL ON FUNCTION public.pilot_assign(text,boolean) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.pilot_assign(text,boolean) TO pilot_writer;

-- While a round is open, reveal counts only. This also covers direct receipt URLs.
CREATE OR REPLACE VIEW public.pilot_dashboard AS
    SELECT p.* FROM public.pilot_review p
    LEFT JOIN public.pilot_invites i USING(participant_id)
    LEFT JOIN public.pilot_validation v ON v.round_id=i.validation_round
    WHERE p.study_group IS DISTINCT FROM 'evaluation' OR v.decided_at IS NOT NULL;

CREATE OR REPLACE VIEW public.pilot_progress AS
    SELECT v.round_id, count(e.receipt) AS total,
           count(e.receipt) FILTER (WHERE i.block_order='A') AS a,
           count(e.receipt) FILTER (WHERE i.block_order='B') AS b
    FROM public.pilot_validation v
    LEFT JOIN public.pilot_invites i ON i.validation_round=v.round_id
    LEFT JOIN public.pilot_eligible e ON e.participant_id=i.participant_id
    WHERE v.decided_at IS NULL GROUP BY v.round_id;

REVOKE ALL ON public.pilot_dashboard, public.pilot_progress FROM PUBLIC;
GRANT SELECT ON public.pilot_dashboard, public.pilot_progress TO pilot_reader;
