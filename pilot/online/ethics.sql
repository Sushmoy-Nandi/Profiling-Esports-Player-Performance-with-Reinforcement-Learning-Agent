-- Apply after common.sql. These are owner self-checks, never an approval.
ALTER TABLE public.pilot_enrollment
    ADD COLUMN IF NOT EXISTS ethics_checks jsonb NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN IF NOT EXISTS ethics_updated_at timestamptz;

CREATE OR REPLACE FUNCTION public.pilot_ethics(draft jsonb)
RETURNS TABLE(checks jsonb, updated_at timestamptz)
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
    IF draft IS NOT NULL THEN
        UPDATE public.pilot_enrollment
        SET ethics_checks=draft, ethics_updated_at=clock_timestamp(),
            enabled=enabled AND draft='{"protocol":true,"consent":true,"storage":true,"decision":true}'::jsonb,
            reviewed_at=CASE WHEN ethics_checks=draft THEN reviewed_at END;
    END IF;
    -- Hold this row through the subsequent open or pause in the same transaction.
    RETURN QUERY SELECT ethics_checks, ethics_updated_at FROM public.pilot_enrollment FOR UPDATE;
END $$;

REVOKE ALL ON FUNCTION public.pilot_ethics(jsonb) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.pilot_ethics(jsonb) TO pilot_writer;
