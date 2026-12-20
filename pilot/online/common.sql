-- Apply after journey.sql. One revocable enrollment link, initially paused.
CREATE TABLE IF NOT EXISTS public.pilot_enrollment (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    code uuid NOT NULL DEFAULT gen_random_uuid(),
    enabled boolean NOT NULL DEFAULT false,
    reviewed_at timestamptz,
    capacity integer NOT NULL DEFAULT 150 CHECK (capacity BETWEEN 1 AND 10000),
    registrations integer NOT NULL DEFAULT 0,
    minute_start timestamptz NOT NULL DEFAULT now(),
    minute_count integer NOT NULL DEFAULT 0,
    CHECK (NOT enabled OR reviewed_at IS NOT NULL)
);
INSERT INTO public.pilot_enrollment DEFAULT VALUES ON CONFLICT DO NOTHING;
REVOKE ALL ON public.pilot_enrollment FROM PUBLIC, pilot_reader, pilot_writer, pilot_trainer;
ALTER TABLE public.pilot_invites ADD COLUMN IF NOT EXISTS join_consent text
    CHECK (join_consent IS NULL OR (join_consent='timing-v2' AND study_group<>'test' AND ui_arm IS NULL));

CREATE OR REPLACE FUNCTION public.pilot_manage_join(action text, reviewed boolean, max_people integer)
RETURNS TABLE(code uuid, enabled boolean, capacity integer, registrations integer, reviewed_at timestamptz)
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
    IF action='open' AND reviewed IS TRUE THEN
        UPDATE public.pilot_enrollment SET enabled=true, reviewed_at=clock_timestamp(), capacity=max_people;
    ELSIF action='pause' THEN
        UPDATE public.pilot_enrollment SET enabled=false;
    ELSIF action='rotate' THEN
        UPDATE public.pilot_enrollment SET code=gen_random_uuid();
    ELSIF action IS DISTINCT FROM 'status' THEN
        RAISE EXCEPTION 'Invalid registration settings';
    END IF;
    RETURN QUERY SELECT e.code,e.enabled,e.capacity,e.registrations,e.reviewed_at FROM public.pilot_enrollment e;
END $$;

-- The first lookup never creates a participant. Issuance shares the cohort assignment lock.
CREATE OR REPLACE FUNCTION public.pilot_join(link text, token text, agreed boolean)
RETURNS text LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE settings public.pilot_enrollment%ROWTYPE;
BEGIN
    IF agreed IS TRUE AND token IS NOT NULL THEN
        PERFORM pg_advisory_xact_lock(230511);
        SELECT * INTO settings FROM public.pilot_enrollment FOR UPDATE;
    ELSE
        SELECT * INTO settings FROM public.pilot_enrollment;
    END IF;
    -- Existing players keep their assignment and consent controls after a pause or rotation.
    IF EXISTS (SELECT FROM public.pilot_invites WHERE token_hash=token AND join_consent='timing-v2'
               AND issued_at > now()-interval '90 days') THEN RETURN 'registered'; END IF;
    IF settings.code::text IS DISTINCT FROM link THEN RETURN 'invalid'; END IF;
    IF settings.enabled IS NOT TRUE THEN RETURN 'paused'; END IF;
    IF settings.registrations >= settings.capacity THEN RETURN 'full'; END IF;
    IF settings.minute_start > now()-interval '1 minute' AND settings.minute_count >= 12 THEN
        RETURN 'busy';
    END IF;
    IF agreed IS NOT TRUE OR token IS NULL THEN RETURN 'open'; END IF;
    IF EXISTS (SELECT FROM public.pilot_invites WHERE token_hash=token) THEN RETURN 'expired'; END IF;
    PERFORM public.pilot_assign(token,false);
    UPDATE public.pilot_invites SET join_consent='timing-v2' WHERE token_hash=token;
    UPDATE public.pilot_enrollment SET registrations=registrations+1,
        minute_count=CASE WHEN minute_start <= now()-interval '1 minute' THEN 1 ELSE minute_count+1 END,
        minute_start=CASE WHEN minute_start <= now()-interval '1 minute' THEN now() ELSE minute_start END;
    RETURN 'registered';
END $$;

REVOKE ALL ON FUNCTION public.pilot_manage_join(text,boolean,integer),
    public.pilot_join(text,text,boolean) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.pilot_manage_join(text,boolean,integer),
    public.pilot_join(text,text,boolean) TO pilot_writer;
