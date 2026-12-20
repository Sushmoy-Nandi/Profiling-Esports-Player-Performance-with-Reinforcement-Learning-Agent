GRANT USAGE ON SCHEMA public TO pilot_reader;
GRANT SELECT ON public.pilot_sessions TO pilot_reader;
ALTER ROLE pilot_reader SET default_transaction_read_only = on;
