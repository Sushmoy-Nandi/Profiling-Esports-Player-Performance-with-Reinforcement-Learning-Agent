-- Showcase data never joins the study, invitation registry or training views.
CREATE TABLE IF NOT EXISTS public.showcase_rounds (
    round_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    receipt_hash text UNIQUE NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    consent text NOT NULL CHECK (consent = 'showcase-v1'),
    mode text NOT NULL,
    notes jsonb NOT NULL CHECK (jsonb_typeof(notes) = 'array' AND jsonb_array_length(notes) = 20),
    summary jsonb NOT NULL CHECK (jsonb_typeof(summary) = 'object')
);
ALTER TABLE public.showcase_rounds DROP CONSTRAINT IF EXISTS showcase_rounds_mode_check;
ALTER TABLE public.showcase_rounds ADD CONSTRAINT showcase_rounds_mode_check CHECK (mode IN ('quick','duel','watch'));
CREATE INDEX IF NOT EXISTS showcase_recent ON public.showcase_rounds (created_at DESC);
REVOKE ALL ON public.showcase_rounds FROM PUBLIC, pilot_reader, pilot_writer, pilot_trainer;
CREATE OR REPLACE VIEW public.showcase_dashboard AS
    SELECT round_id, created_at, mode, consent, summary, notes FROM public.showcase_rounds
    WHERE created_at > now() - interval '30 days';
REVOKE ALL ON public.showcase_dashboard FROM PUBLIC, pilot_writer, pilot_trainer;
GRANT SELECT ON public.showcase_dashboard TO pilot_reader;

CREATE OR REPLACE FUNCTION public.save_showcase(token_hash text, permission text, game text,
                                                trials jsonb, result jsonb)
RETURNS uuid LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE saved public.showcase_rounds%ROWTYPE;
BEGIN
    PERFORM pg_advisory_xact_lock(230527);
    SELECT * INTO saved FROM public.showcase_rounds WHERE receipt_hash = token_hash;
    IF FOUND THEN
        IF saved.mode = game AND saved.notes = trials AND saved.consent = permission
           AND coalesce(saved.summary->>'game', 'rhythm') = coalesce(result->>'game', 'rhythm') THEN
            RETURN saved.round_id;
        END IF;
        RETURN NULL;
    END IF;
    IF (SELECT count(*) FROM public.showcase_rounds WHERE created_at > now()-interval '1 day') >= 500 THEN
        RAISE EXCEPTION 'Showcase daily limit' USING ERRCODE = 'P0527';
    END IF;
    INSERT INTO public.showcase_rounds (receipt_hash,consent,mode,notes,summary)
        VALUES (token_hash,permission,game,trials,result) RETURNING round_id INTO saved.round_id;
    RETURN saved.round_id;
END $$;

CREATE OR REPLACE FUNCTION public.remove_showcase(token_hash text)
RETURNS void LANGUAGE sql SECURITY DEFINER SET search_path = pg_catalog AS $$
    DELETE FROM public.showcase_rounds WHERE receipt_hash = token_hash
        OR created_at <= now()-interval '30 days';
$$;
REVOKE ALL ON FUNCTION public.save_showcase(text,text,text,jsonb,jsonb), public.remove_showcase(text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.save_showcase(text,text,text,jsonb,jsonb), public.remove_showcase(text) TO pilot_writer;
