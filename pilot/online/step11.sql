-- Apply after schema.sql and reader.sql, as owner in one transaction.
CREATE TABLE IF NOT EXISTS public.pilot_invites (
    participant_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    token_hash text NOT NULL UNIQUE,
    issued_at timestamptz NOT NULL DEFAULT now(),
    study_group text NOT NULL CHECK (study_group IN ('development','evaluation','test')),
    block_order text NOT NULL CHECK (block_order IN ('A','B')),
    withdrawn_at timestamptz
);
CREATE TABLE IF NOT EXISTS public.pilot_counts (
    day date NOT NULL DEFAULT current_date,
    reason text NOT NULL,
    total bigint NOT NULL DEFAULT 1,
    PRIMARY KEY (day, reason)
);
REVOKE ALL ON public.pilot_invites, public.pilot_counts FROM PUBLIC;
ALTER TABLE public.pilot_sessions
    ADD COLUMN IF NOT EXISTS participant_id uuid REFERENCES public.pilot_invites,
    ADD COLUMN IF NOT EXISTS training_opt_in boolean NOT NULL DEFAULT false,
    ADD COLUMN IF NOT EXISTS trial_hash text,
    ADD COLUMN IF NOT EXISTS disposition text NOT NULL DEFAULT 'legacy';
CREATE INDEX IF NOT EXISTS pilot_trial_lookup ON public.pilot_sessions(trial_hash);
CREATE UNIQUE INDEX IF NOT EXISTS pilot_one_selected ON public.pilot_sessions(participant_id)
    WHERE disposition='eligible';

CREATE OR REPLACE FUNCTION public.pilot_issue(token text, cohort text) RETURNS text
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE assigned text;
BEGIN
    PERFORM pg_advisory_xact_lock(230511);
    SELECT CASE WHEN count(*) FILTER (WHERE block_order='A') <= count(*) FILTER (WHERE block_order='B')
                THEN 'A' ELSE 'B' END INTO assigned
    FROM public.pilot_invites WHERE study_group=cohort AND issued_at > now()-interval '90 days';
    INSERT INTO public.pilot_invites(token_hash,study_group,block_order) VALUES(token,cohort,assigned);
    RETURN assigned;
END $$;

CREATE OR REPLACE FUNCTION public.pilot_lookup(token text)
RETURNS TABLE(block_order text, can_opt_in boolean)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = pg_catalog AS $$
    SELECT block_order, study_group <> 'test' AND withdrawn_at IS NULL
    FROM public.pilot_invites WHERE token_hash=token AND issued_at > now()-interval '90 days';
$$;

CREATE OR REPLACE FUNCTION public.pilot_withdraw(token text) RETURNS boolean
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
BEGIN
    UPDATE public.pilot_invites SET withdrawn_at=coalesce(withdrawn_at,now()) WHERE token_hash=token;
    RETURN FOUND;
END $$;

CREATE OR REPLACE FUNCTION public.pilot_count(category text) RETURNS void
LANGUAGE sql SECURITY DEFINER SET search_path = pg_catalog AS $$
    INSERT INTO public.pilot_counts(reason) VALUES (category)
    ON CONFLICT (day,reason) DO UPDATE SET total=public.pilot_counts.total+1;
$$;

CREATE OR REPLACE FUNCTION public.pilot_record(
    token text, rid uuid, version text, opted boolean, fingerprint text, payload jsonb, result jsonb
) RETURNS text LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE person public.pilot_invites%ROWTYPE;
        prior public.pilot_sessions%ROWTYPE;
        reason text;
BEGIN
    -- Serialize the small pilot's duplicate checks, including concurrent retries.
    PERFORM pg_advisory_xact_lock(230511);
    IF token IS NOT NULL THEN
        SELECT * INTO person FROM public.pilot_invites
            WHERE token_hash=token AND issued_at > now()-interval '90 days' FOR UPDATE;
        IF NOT FOUND OR person.block_order IS DISTINCT FROM payload->>'order'
            OR version <> 'timing-v2' THEN RETURN 'invalid_invite'; END IF;
    END IF;
    IF opted AND (person.participant_id IS NULL OR person.study_group='test'
                  OR person.withdrawn_at IS NOT NULL) THEN RETURN 'invalid_consent'; END IF;

    SELECT * INTO prior FROM public.pilot_sessions WHERE receipt=rid;
    IF FOUND THEN
        PERFORM public.pilot_count('duplicate_receipt');
        IF prior.session_data=payload AND prior.participant_id IS NOT DISTINCT FROM person.participant_id
           AND prior.consent=version AND prior.training_opt_in=opted THEN RETURN 'retry'; END IF;
        RETURN 'conflict';
    END IF;

    reason := CASE
        WHEN version <> 'timing-v2' THEN 'legacy'
        WHEN person.participant_id IS NULL THEN 'shared'
        WHEN person.study_group='test' THEN 'test'
        WHEN person.withdrawn_at IS NOT NULL THEN 'withdrawn'
        WHEN NOT opted THEN 'opt_out'
        WHEN (result->>'unreliable_frames')::boolean IS DISTINCT FROM false THEN 'frame_quality'
        WHEN EXISTS (SELECT 1 FROM public.pilot_sessions WHERE trial_hash=fingerprint) THEN 'replay'
        WHEN EXISTS (SELECT 1 FROM public.pilot_sessions WHERE participant_id=person.participant_id
                     AND disposition='eligible') THEN 'repeat'
        ELSE 'eligible' END;
    INSERT INTO public.pilot_sessions(receipt,consent,participant_id,training_opt_in,trial_hash,
                                      session_data,report,disposition)
    VALUES(rid,version,person.participant_id,opted,fingerprint,payload,result,reason);
    RETURN reason;
END $$;

CREATE OR REPLACE VIEW public.pilot_review AS
    SELECT s.receipt,s.created_at,s.consent,s.report,s.participant_id,s.training_opt_in,i.study_group,
           CASE WHEN i.withdrawn_at IS NOT NULL AND s.training_opt_in THEN 'withdrawn'
                ELSE s.disposition END AS eligibility
    FROM public.pilot_sessions s LEFT JOIN public.pilot_invites i USING(participant_id)
    WHERE s.created_at > now()-interval '90 days';

-- Only this projection is a source for future adaptation, never the dashboard CSV.
CREATE OR REPLACE VIEW public.pilot_eligible AS
    SELECT participant_id,study_group,receipt,created_at,report
    FROM public.pilot_review
    WHERE eligibility='eligible' AND consent='timing-v2' AND training_opt_in
      AND study_group IN ('development','evaluation');

CREATE OR REPLACE FUNCTION public.expire_timing_sessions() RETURNS void
LANGUAGE sql SECURITY DEFINER SET search_path = pg_catalog AS $$
    DELETE FROM public.pilot_sessions WHERE created_at <= now()-interval '90 days';
    DELETE FROM public.pilot_invites i WHERE issued_at <= now()-interval '90 days'
        AND NOT EXISTS (SELECT 1 FROM public.pilot_sessions s WHERE s.participant_id=i.participant_id);
    DELETE FROM public.pilot_counts WHERE day <= current_date-90;
$$;

REVOKE ALL ON public.pilot_review, public.pilot_eligible FROM PUBLIC;
GRANT SELECT ON public.pilot_review, public.pilot_counts TO pilot_reader;
-- Existing installations used a table-wide INSERT grant before eligibility existed.
REVOKE INSERT ON public.pilot_sessions FROM pilot_writer;
GRANT INSERT (receipt,consent,session_data,report) ON public.pilot_sessions TO pilot_writer;
REVOKE ALL ON FUNCTION public.pilot_issue(text,text), public.pilot_lookup(text),
    public.pilot_withdraw(text), public.pilot_count(text),
    public.pilot_record(text,uuid,text,boolean,text,jsonb,jsonb) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.pilot_issue(text,text), public.pilot_lookup(text),
    public.pilot_withdraw(text), public.pilot_count(text),
    public.pilot_record(text,uuid,text,boolean,text,jsonb,jsonb) TO pilot_writer;
