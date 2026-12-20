CREATE TABLE IF NOT EXISTS public.pilot_sessions (
    receipt uuid PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now(),
    consent text NOT NULL,
    session_data jsonb NOT NULL,
    report jsonb NOT NULL
);
REVOKE ALL ON public.pilot_sessions FROM PUBLIC;
CREATE OR REPLACE FUNCTION public.expire_timing_sessions() RETURNS void
LANGUAGE sql SECURITY DEFINER SET search_path = pg_catalog AS $$
    DELETE FROM public.pilot_sessions WHERE created_at < now() - interval '90 days';
$$;
REVOKE ALL ON FUNCTION public.expire_timing_sessions() FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO pilot_writer;
GRANT INSERT (receipt,consent,session_data,report) ON public.pilot_sessions TO pilot_writer;
GRANT EXECUTE ON FUNCTION public.expire_timing_sessions() TO pilot_writer;
-- Fresh installs also need reader.sql and then step11.sql, in that order.
