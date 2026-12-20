-- Apply as owner after step13.sql. Create the pilot_trainer login separately.
CREATE TABLE IF NOT EXISTS public.model_versions (
    model_id text PRIMARY KEY,
    artifact jsonb,
    base_hash text NOT NULL,
    feature_schema jsonb NOT NULL,
    config_hash text NOT NULL,
    cutoff timestamptz NOT NULL,
    metrics jsonb NOT NULL,
    CHECK ((model_id='v1-100-timing') = (artifact IS NULL)),
    CHECK (artifact IS NULL OR (artifact->>'model_id'=model_id AND artifact->>'source'='human'))
);
CREATE TABLE IF NOT EXISTS public.active_model (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    active_id text NOT NULL REFERENCES public.model_versions,
    previous_id text REFERENCES public.model_versions,
    CHECK (active_id IS DISTINCT FROM previous_id)
);
CREATE TABLE IF NOT EXISTS public.training_runs (
    week_start date PRIMARY KEY,
    completed_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    result jsonb NOT NULL
);

-- Return only the projection used by the trainer. No invitations, raw logs or absolute timestamps of taps.
CREATE OR REPLACE VIEW public.pilot_training WITH (security_barrier=true) AS
SELECT e.participant_id, e.study_group, e.receipt, e.created_at, i.issued_at, i.block_order, i.validation_round,
       s.trial_hash, md5(e.report::text || s.session_data::text) AS snapshot,
       e.report->>'base_model_hash' AS base_hash, e.report->>'served_model_id' AS served_id,
       e.report->>'protocol_version' AS protocol, e.report->>'feature_version' AS feature_version,
       (e.report->>'rejected_trials')::integer AS rejected_trials,
       (e.report->>'unusual_timing')::boolean AS unusual_timing,
       e.report->'hit_pct' AS scores,
       (SELECT array[
            avg(coalesce(NOT wrong AND abs(ms)<=50,false)::int), avg(wrong::int), avg((ms IS NULL)::int),
            avg(coalesce(ms < -50,false)::int), avg(coalesce(ms > 50,false)::int),
            percentile_cont(0.25) WITHIN GROUP (ORDER BY ms),
            percentile_cont(0.50) WITHIN GROUP (ORDER BY ms),
            percentile_cont(0.75) WITHIN GROUP (ORDER BY ms), stddev_pop(ms)
        ]::double precision[]
        FROM (SELECT (t->>'key_ms')::float8 - (t->>'beat_ms')::float8 AS ms,
                     coalesce(t->>'key' <> t->>'target', false) AS wrong
              FROM jsonb_array_elements(s.session_data->'trials') t
              WHERE t->>'block'='standard' AND t->'valid'='true'::jsonb) taps
        HAVING count(*)=100 AND min(ms)>=-120 AND max(ms)<=250) AS features
FROM public.pilot_eligible e JOIN public.pilot_sessions s USING(receipt)
JOIN public.pilot_invites i ON i.participant_id=e.participant_id;

CREATE OR REPLACE FUNCTION public.pilot_active() RETURNS jsonb
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
    SELECT artifact FROM public.active_model JOIN public.model_versions ON model_id=active_id
$$;
CREATE OR REPLACE FUNCTION public.pilot_lock_inputs() RETURNS void
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
    LOCK TABLE public.pilot_invites, public.pilot_sessions IN SHARE MODE;
END $$;

REVOKE ALL ON public.model_versions, public.active_model, public.training_runs,
    public.pilot_training FROM PUBLIC, pilot_reader, pilot_writer;
REVOKE ALL ON FUNCTION public.pilot_active(), public.pilot_lock_inputs() FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.pilot_active() TO pilot_writer;
GRANT USAGE ON SCHEMA public TO pilot_trainer;
GRANT EXECUTE ON FUNCTION public.pilot_lock_inputs() TO pilot_trainer;
GRANT SELECT ON public.pilot_training TO pilot_trainer;
GRANT SELECT, INSERT ON public.model_versions, public.training_runs, public.pilot_validation TO pilot_trainer;
GRANT UPDATE (verdict, decided_at) ON public.pilot_validation TO pilot_trainer;
GRANT SELECT, UPDATE (active_id, previous_id) ON public.active_model TO pilot_trainer;

-- An exact retry can cross a promotion. Only return the original report after
-- pilot_record has matched receipt, invitation, consent and full session payload.
CREATE OR REPLACE FUNCTION public.pilot_submit(
    token text, rid uuid, version text, opted boolean, fingerprint text, payload jsonb, result jsonb
) RETURNS TABLE(state text, original jsonb)
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
    state := public.pilot_record(token,rid,version,opted,fingerprint,payload,result);
    IF state='retry' THEN
        SELECT report INTO STRICT original FROM public.pilot_sessions WHERE receipt=rid;
    END IF;
    RETURN NEXT;
END $$;
REVOKE ALL ON FUNCTION public.pilot_submit(text,uuid,text,boolean,text,jsonb,jsonb) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.pilot_submit(text,uuid,text,boolean,text,jsonb,jsonb) TO pilot_writer;
