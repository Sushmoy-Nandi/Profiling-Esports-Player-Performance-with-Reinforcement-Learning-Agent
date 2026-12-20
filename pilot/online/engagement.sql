-- Apply as owner after monitor.sql. NULL means outside the randomized pilot.
ALTER TABLE public.pilot_invites ADD COLUMN IF NOT EXISTS ui_arm text
    CHECK (ui_arm IS NULL OR (ui_arm IN ('control','journey') AND study_group='test' AND validation_round IS NULL));

-- If the previous build is restored it cannot obtain UI consent. Close only those links there.
CREATE OR REPLACE FUNCTION public.pilot_lookup(token text)
RETURNS TABLE(block_order text, can_opt_in boolean)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
    SELECT i.block_order, i.study_group <> 'test' AND i.withdrawn_at IS NULL
    FROM public.pilot_invites i WHERE token_hash=token AND ui_arm IS NULL
        AND issued_at > now()-interval '90 days';
$$;

CREATE OR REPLACE FUNCTION public.pilot_assign_ui(token text)
RETURNS TABLE(assigned text, arm text)
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
    PERFORM pg_advisory_xact_lock(230511);
    IF EXISTS (SELECT FROM public.pilot_validation WHERE decided_at IS NULL) THEN RETURN; END IF;
    -- Randomize ties, balancing UI first and then order within that UI.
    SELECT u.name INTO arm FROM (VALUES ('control'),('journey')) u(name)
    LEFT JOIN public.pilot_invites i ON i.ui_arm=u.name AND i.issued_at > now()-interval '90 days'
    GROUP BY u.name ORDER BY count(i.participant_id), random() LIMIT 1;
    SELECT o.name INTO assigned FROM (VALUES ('A'),('B')) o(name)
    LEFT JOIN public.pilot_invites i ON i.ui_arm=arm AND i.block_order=o.name
        AND i.issued_at > now()-interval '90 days'
    GROUP BY o.name ORDER BY count(i.participant_id), random() LIMIT 1;
    INSERT INTO public.pilot_invites(token_hash,study_group,block_order,ui_arm)
        VALUES(token,'test',assigned,arm);
    RETURN NEXT;
END $$;

CREATE OR REPLACE FUNCTION public.pilot_entry(token text)
RETURNS TABLE(block_order text, can_opt_in boolean, ui_version text, ui_pilot boolean)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
    SELECT i.block_order, i.study_group <> 'test' AND i.withdrawn_at IS NULL,
           coalesce(i.ui_arm, CASE WHEN i.study_group='test' THEN 'journey' ELSE 'control' END),
           i.ui_arm IS NOT NULL
    FROM public.pilot_invites i WHERE token_hash=token AND issued_at > now()-interval '90 days';
$$;

-- One row per link. No event log, partial trials or separate device identifier.
CREATE TABLE IF NOT EXISTS public.pilot_ui_responses (
    participant_id uuid PRIMARY KEY REFERENCES public.pilot_invites ON DELETE CASCADE,
    recorded_at timestamptz NOT NULL DEFAULT now(),
    stage integer CHECK(stage BETWEEN 0 AND 4),
    stopped_rating integer CHECK(stopped_rating BETWEEN 1 AND 5),
    stopped_round integer CHECK(stopped_round BETWEEN 1 AND 4),
    finished_rating integer CHECK(finished_rating BETWEEN 1 AND 5),
    finished_round integer CHECK(finished_round BETWEEN 1 AND 4)
);
REVOKE ALL ON public.pilot_ui_responses FROM PUBLIC, pilot_writer, pilot_reader, pilot_trainer;

CREATE OR REPLACE FUNCTION public.pilot_ui_response(token text, permission text, completed integer,
                                                    outcome text, rating integer, longest integer)
RETURNS boolean LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE pid uuid;
BEGIN
    SELECT participant_id INTO pid FROM public.pilot_invites WHERE token_hash=token
        AND ui_arm IS NOT NULL AND issued_at > now()-interval '90 days' FOR UPDATE;
    IF NOT FOUND THEN RETURN false; END IF;
    IF permission='progress-v1' AND completed BETWEEN 0 AND 4
        AND outcome IS NULL AND rating IS NULL AND longest IS NULL THEN
        INSERT INTO public.pilot_ui_responses AS r(participant_id,stage) VALUES(pid,completed)
        ON CONFLICT(participant_id) DO UPDATE SET stage=greatest(r.stage,excluded.stage);
    ELSIF permission='feedback-v1' AND completed IS NULL AND outcome IN ('finished','stopped')
        AND (rating IS NOT NULL OR longest IS NOT NULL) THEN
        INSERT INTO public.pilot_ui_responses AS r
            (participant_id,stopped_rating,stopped_round,finished_rating,finished_round)
        VALUES(pid, CASE WHEN outcome='stopped' THEN rating END, CASE WHEN outcome='stopped' THEN longest END,
                    CASE WHEN outcome='finished' THEN rating END, CASE WHEN outcome='finished' THEN longest END)
        ON CONFLICT(participant_id) DO UPDATE SET
            stopped_rating=coalesce(r.stopped_rating,excluded.stopped_rating),
            stopped_round=coalesce(r.stopped_round,excluded.stopped_round),
            finished_rating=coalesce(r.finished_rating,excluded.finished_rating),
            finished_round=coalesce(r.finished_round,excluded.finished_round);
    ELSE RETURN false;
    END IF;
    RETURN true;
END $$;

-- Use only the first saved session for quality. A later consented save can confirm a lost finish event.
CREATE OR REPLACE VIEW public.pilot_ui_sample AS
SELECT i.ui_arm, i.block_order,
    CASE WHEN s.confirmed THEN 4 ELSE r.stage END AS stage,
    r.stopped_rating,r.stopped_round,r.finished_rating,r.finished_round,
    s.confirmed, s.report->'hit_pct' AS hits, (s.session_data->>'frame_ms')::float8 AS frame_ms,
    t.*
FROM public.pilot_invites i
LEFT JOIN public.pilot_ui_responses r USING(participant_id)
LEFT JOIN LATERAL (
    SELECT session_data,report,bool_or(report->>'progress_consent'='progress-v1') OVER () AS confirmed
    FROM public.pilot_sessions WHERE participant_id=i.participant_id AND disposition='test'
        AND report->>'ui_consent'='ui-v1' AND created_at > now()-interval '90 days'
    ORDER BY created_at,receipt LIMIT 1
) s ON true
LEFT JOIN LATERAL (
    SELECT avg(offset_ms) FILTER (WHERE baseline) AS bias,
           stddev_pop(offset_ms) FILTER (WHERE baseline) AS spread,
           count(*) FILTER (WHERE baseline AND wrong_lane) AS wrong,
           count(*) FILTER (WHERE baseline AND offset_ms IS NULL) AS omissions,
           100.0::float8*count(*) FILTER (WHERE NOT valid)/nullif(count(*),0) AS invalid,
           avg(gap_ms)/1000 AS break_seconds
    FROM (
        SELECT valid AND block='standard' AS baseline, valid, key_ms-beat_ms AS offset_ms,
               key<>target AS wrong_lane,
               CASE WHEN block<>lag(block) OVER w THEN onset_ms-lag(beat_ms) OVER w-300 END AS gap_ms
        FROM ROWS FROM (jsonb_to_recordset(s.session_data->'trials') AS
            (block text,valid boolean,key text,target text,key_ms float8,beat_ms float8,onset_ms float8))
            WITH ORDINALITY AS trials
        WINDOW w AS (ORDER BY ordinality)
    ) a
) t ON true
WHERE i.ui_arm IS NOT NULL AND i.issued_at > now()-interval '90 days';

REVOKE ALL ON public.pilot_ui_sample FROM PUBLIC, pilot_writer, pilot_trainer;
GRANT SELECT ON public.pilot_ui_sample TO pilot_reader;
REVOKE ALL ON FUNCTION public.pilot_assign_ui(text), public.pilot_entry(text),
    public.pilot_ui_response(text,text,integer,text,integer,integer) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.pilot_assign_ui(text), public.pilot_entry(text),
    public.pilot_ui_response(text,text,integer,text,integer,integer) TO pilot_writer;

CREATE OR REPLACE FUNCTION public.expire_timing_sessions() RETURNS void
LANGUAGE sql SECURITY DEFINER SET search_path=pg_catalog AS $$
    DELETE FROM public.pilot_ui_responses WHERE recorded_at <= now()-interval '90 days';
    DELETE FROM public.pilot_sessions WHERE created_at <= now()-interval '90 days';
    DELETE FROM public.pilot_invites i WHERE issued_at <= now()-interval '90 days'
        AND NOT EXISTS (SELECT 1 FROM public.pilot_sessions s WHERE s.participant_id=i.participant_id);
    DELETE FROM public.pilot_counts WHERE day <= current_date-90;
$$;
