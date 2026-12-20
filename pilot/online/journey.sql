-- Owner migration after engagement.sql, in one transaction. Keep the A/B pilot independent.
DO $$
BEGIN
    -- Round creation and submissions share this lock. Leave the scheduler's own lock free.
    PERFORM pg_advisory_xact_lock(230511);
    IF EXISTS (SELECT FROM public.pilot_validation WHERE decided_at IS NULL)
       OR EXISTS (SELECT FROM public.pilot_eligible WHERE report->>'ui_version' IS DISTINCT FROM 'journey') THEN
        RAISE EXCEPTION 'Finish the current study cohort before switching the production interface';
    END IF;
END $$;

-- Only the separate randomized test has a ui_arm. Withdrawing never changes the layout.
CREATE OR REPLACE FUNCTION public.pilot_entry(token text)
RETURNS TABLE(block_order text, can_opt_in boolean, ui_version text, ui_pilot boolean)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
    SELECT i.block_order,
           i.study_group IN ('development','evaluation') AND i.ui_arm IS NULL AND i.withdrawn_at IS NULL,
           coalesce(i.ui_arm,'journey'), i.ui_arm IS NOT NULL
    FROM public.pilot_invites i WHERE token_hash=token AND issued_at > now()-interval '90 days';
$$;

-- The dashboard, training projection, pending round counts and rollback all use this classification.
CREATE OR REPLACE VIEW public.pilot_review AS
    SELECT s.receipt,s.created_at,s.consent,s.report,s.participant_id,s.training_opt_in,i.study_group,
           CASE WHEN i.withdrawn_at IS NOT NULL AND s.training_opt_in THEN 'withdrawn'
                WHEN s.disposition='eligible' AND (s.report->>'ui_version' IS DISTINCT FROM 'journey'
                    OR i.ui_arm IS NOT NULL OR s.report->>'ui_consent' IS NOT NULL) THEN 'excluded_ui'
                ELSE s.disposition END AS eligibility
    FROM public.pilot_sessions s LEFT JOIN public.pilot_invites i USING(participant_id)
    WHERE s.created_at > now()-interval '90 days';
