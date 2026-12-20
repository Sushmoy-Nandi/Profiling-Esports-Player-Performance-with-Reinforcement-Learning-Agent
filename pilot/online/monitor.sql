-- Owner migration after model_registry.sql. Only the aggregate view goes to the dashboard.
ALTER TABLE public.active_model ADD COLUMN IF NOT EXISTS generation bigint NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS paused boolean NOT NULL DEFAULT false;
ALTER TABLE public.model_versions ADD COLUMN IF NOT EXISTS disabled_reason text;
CREATE TABLE IF NOT EXISTS public.pilot_members (
    round_id bigint NOT NULL REFERENCES public.pilot_validation,
    model_id text NOT NULL,
    receipt uuid NOT NULL REFERENCES public.pilot_sessions ON DELETE CASCADE,
    PRIMARY KEY(round_id,receipt)
);
CREATE TABLE IF NOT EXISTS public.pilot_shadow (
    receipt uuid PRIMARY KEY REFERENCES public.pilot_sessions ON DELETE CASCADE,
    generation bigint NOT NULL, previous_id text NOT NULL,
    preview numeric NOT NULL, wide numeric NOT NULL, consumed boolean NOT NULL DEFAULT false
);
CREATE TABLE IF NOT EXISTS public.pilot_events (
    event_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    occurred_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    reason text NOT NULL, model_id text NOT NULL, comparison_id text,
    active_mae numeric, previous_mae numeric
);
REVOKE ALL ON public.pilot_members, public.pilot_shadow, public.pilot_events
    FROM PUBLIC, pilot_writer, pilot_reader, pilot_trainer;
GRANT INSERT ON public.pilot_members TO pilot_trainer;

CREATE OR REPLACE FUNCTION public.pilot_generation() RETURNS trigger
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
    IF NEW.active_id IS DISTINCT FROM OLD.active_id OR NEW.previous_id IS DISTINCT FROM OLD.previous_id THEN
        IF EXISTS (SELECT FROM public.model_versions WHERE model_id IN (NEW.active_id,NEW.previous_id)
                   AND disabled_reason IS NOT NULL) THEN
            RAISE EXCEPTION 'Retired version';
        END IF;
        NEW.generation := OLD.generation+1;
    END IF;
    RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER pilot_generation BEFORE UPDATE ON public.active_model
    FOR EACH ROW EXECUTE FUNCTION public.pilot_generation();

-- Never expose a general pointer update to the game, trainer or dashboard.
CREATE OR REPLACE FUNCTION public.pilot_retire(ids text[], why text) RETURNS void
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE a public.active_model%ROWTYPE;
        target text := 'v1-100-timing';
BEGIN
    SELECT * INTO a FROM public.active_model FOR UPDATE;
    IF NOT FOUND THEN RETURN; END IF;
    UPDATE public.model_versions SET disabled_reason=why
        WHERE model_id=ANY(ids) AND model_id<>'v1-100-timing' AND disabled_reason IS NULL;
    IF NOT (a.active_id=ANY(ids) OR coalesce(a.previous_id=ANY(ids),false)) THEN RETURN; END IF;
    IF NOT a.active_id=ANY(ids) THEN
        target := a.active_id;
    ELSIF EXISTS (SELECT FROM public.model_versions WHERE model_id=a.previous_id
                  AND disabled_reason IS NULL AND artifact->>'model_id'=model_id
                  AND base_hash=(SELECT base_hash FROM public.model_versions WHERE model_id='v1-100-timing')) THEN
        target := a.previous_id;
    END IF;
    UPDATE public.active_model SET active_id=target, paused=true,
        previous_id=CASE WHEN target<>'v1-100-timing' THEN 'v1-100-timing' END;
    INSERT INTO public.pilot_events(reason,model_id,comparison_id) VALUES(why,a.active_id,target);
    UPDATE public.pilot_validation SET decided_at=clock_timestamp(),
        verdict=jsonb_build_object('decision','KEEP','failed',jsonb_build_array(why))
        WHERE decided_at IS NULL;
END $$;

CREATE OR REPLACE FUNCTION public.pilot_fault(expected bigint, bad text[]) RETURNS void
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
    PERFORM pg_advisory_xact_lock(230511);
    IF EXISTS (SELECT FROM public.active_model WHERE generation=expected
        AND (active_id=ANY(bad) OR previous_id=ANY(bad))) THEN
        PERFORM public.pilot_retire(bad,'invalid_forecast');
    END IF;
END $$;

CREATE OR REPLACE FUNCTION public.pilot_serving()
RETURNS TABLE(epoch bigint, current_id text, current_model jsonb, prior_id text, prior_model jsonb)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
    SELECT a.generation,a.active_id,m.artifact,a.previous_id,p.artifact
    FROM public.active_model a LEFT JOIN public.model_versions m ON m.model_id=a.active_id
    LEFT JOIN public.model_versions p ON p.model_id=a.previous_id
$$;

-- pilot_record serializes submissions via lock 230511. Only a first eligible
-- upload can add a pair. A retry returns the original report without a new pair.
CREATE OR REPLACE FUNCTION public.pilot_monitored_submit(
    token text, rid uuid, version text, opted boolean, fingerprint text, payload jsonb, result jsonb,
    epoch bigint, shadow numeric[]
) RETURNS TABLE(state text, original jsonb)
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE a public.active_model%ROWTYPE;
        batch uuid[];
        current_error numeric;
        prior_error numeric;
BEGIN
    SELECT * INTO state, original FROM public.pilot_submit(token,rid,version,opted,fingerprint,payload,result);
    IF state='eligible' AND shadow IS NOT NULL THEN
        SELECT * INTO STRICT a FROM public.active_model FOR UPDATE;
        IF a.generation<>epoch OR a.previous_id IS NULL OR array_length(shadow,1) IS DISTINCT FROM 2 THEN
            RAISE EXCEPTION 'Stale comparison' USING ERRCODE='40001';
        END IF;
        INSERT INTO public.pilot_shadow(receipt,generation,previous_id,preview,wide)
            VALUES(rid,epoch,a.previous_id,shadow[1],shadow[2]);
        SELECT array_agg(receipt),
            avg(((report#>>'{gains_pp,preview,absolute_error}')::numeric+
                 (report#>>'{gains_pp,wide,absolute_error}')::numeric)/2),
            avg((abs(preview-(report#>>'{gains_pp,preview,observed}')::numeric)+
                 abs(wide-(report#>>'{gains_pp,wide,observed}')::numeric))/2)
        INTO batch,current_error,prior_error FROM public.pilot_shadow
        JOIN public.pilot_eligible USING(receipt)
        WHERE generation=epoch AND NOT consumed;
        IF cardinality(batch)=20 THEN
            UPDATE public.pilot_shadow SET consumed=true WHERE receipt=ANY(batch);
            INSERT INTO public.pilot_events(reason,model_id,comparison_id,active_mae,previous_mae)
                VALUES('batch',a.active_id,a.previous_id,current_error,prior_error);
            IF round(current_error-prior_error,10)>1 THEN
                PERFORM public.pilot_retire(ARRAY[a.active_id],'mae_regression');
            END IF;
        END IF;
    END IF;
    RETURN NEXT;
END $$;

-- A model-use withdrawal leaves the study report intact. Study deletion and
-- the 90-day expiry job also delete the underlying session.
CREATE OR REPLACE FUNCTION public.pilot_forget(rid uuid, why text) RETURNS void
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE affected text[];
BEGIN
    DELETE FROM public.pilot_shadow WHERE receipt=rid;
    SELECT array_agg(DISTINCT model_id) INTO affected FROM public.pilot_members WHERE receipt=rid;
    IF affected IS NOT NULL THEN
        PERFORM public.pilot_retire(affected,why);
        UPDATE public.pilot_validation SET decided_at=coalesce(decided_at,clock_timestamp()),
            verdict=coalesce(verdict,'{"decision":"KEEP","failed":["stale_snapshot"]}'::jsonb),
            frozen=jsonb_build_object('retired',true)
            WHERE round_id IN (SELECT round_id FROM public.pilot_members WHERE receipt=rid);
        DELETE FROM public.pilot_members WHERE receipt=rid;
    END IF;
END $$;

CREATE OR REPLACE FUNCTION public.pilot_cleanup() RETURNS trigger
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
    IF TG_OP='DELETE' THEN
        PERFORM public.pilot_forget(OLD.receipt,'expired_or_deleted');
        RETURN OLD;
    END IF;
    PERFORM public.pilot_forget(receipt,'withdrawn') FROM public.pilot_sessions
        WHERE participant_id=NEW.participant_id;
    RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER pilot_forget_session BEFORE DELETE ON public.pilot_sessions
    FOR EACH ROW EXECUTE FUNCTION public.pilot_cleanup();
CREATE OR REPLACE TRIGGER pilot_forget_permission AFTER UPDATE OF withdrawn_at ON public.pilot_invites
    FOR EACH ROW WHEN (OLD.withdrawn_at IS NULL AND NEW.withdrawn_at IS NOT NULL)
    EXECUTE FUNCTION public.pilot_cleanup();

CREATE OR REPLACE FUNCTION public.pilot_delete_study(token text) RETURNS boolean
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE pid uuid;
BEGIN
    PERFORM pg_advisory_xact_lock(230511);
    SELECT participant_id INTO pid FROM public.pilot_invites WHERE token_hash=token FOR UPDATE;
    IF NOT FOUND THEN RETURN false; END IF;
    DELETE FROM public.pilot_sessions WHERE participant_id=pid;
    DELETE FROM public.pilot_invites WHERE participant_id=pid;
    RETURN true;
END $$;
REVOKE ALL ON FUNCTION public.pilot_retire(text[],text), public.pilot_fault(bigint,text[]),
    public.pilot_forget(uuid,text), public.pilot_serving(), public.pilot_delete_study(text),
    public.pilot_monitored_submit(text,uuid,text,boolean,text,jsonb,jsonb,bigint,numeric[]) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.pilot_fault(bigint,text[]) TO pilot_trainer;
GRANT EXECUTE ON FUNCTION public.pilot_serving(), public.pilot_delete_study(text),
    public.pilot_monitored_submit(text,uuid,text,boolean,text,jsonb,jsonb,bigint,numeric[]) TO pilot_writer;

CREATE OR REPLACE VIEW public.pilot_monitor AS
SELECT a.active_id,a.previous_id,a.paused,
    (SELECT count(*) FROM public.pilot_eligible) AS eligible,
    (SELECT count(*) FROM public.pilot_shadow s JOIN public.pilot_eligible USING(receipt)
        WHERE s.generation=a.generation AND NOT consumed) AS paired,
    (SELECT jsonb_build_object('at',completed_at,'result',result) FROM public.training_runs
        ORDER BY completed_at DESC LIMIT 1) AS last_run,
    (SELECT jsonb_build_object('at',decided_at,'result',verdict) FROM public.pilot_validation
        WHERE decided_at IS NOT NULL ORDER BY decided_at DESC LIMIT 1) AS last_decision,
    (SELECT to_jsonb(e) FROM public.pilot_events e WHERE reason<>'batch' ORDER BY event_id DESC LIMIT 1) AS alert,
    (SELECT to_jsonb(e) FROM public.pilot_events e WHERE reason='batch'
        AND NOT EXISTS (SELECT FROM public.pilot_validation WHERE decided_at IS NULL)
        ORDER BY event_id DESC LIMIT 1) AS batch
FROM public.active_model a;
REVOKE ALL ON public.pilot_monitor FROM PUBLIC;
GRANT SELECT ON public.pilot_monitor TO pilot_reader;
