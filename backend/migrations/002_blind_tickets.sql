CREATE TABLE blind_sets (
    id uuid PRIMARY KEY,
    dataset_id uuid NOT NULL REFERENCES datasets(id),
    pair_key text NOT NULL,
    volunteer text NOT NULL,
    state text NOT NULL DEFAULT 'open' CHECK (state IN ('open','in_model','archived')),
    supersedes uuid REFERENCES blind_sets(id),
    created_by uuid NOT NULL REFERENCES users(id),
    created_at timestamptz NOT NULL DEFAULT now(),
    completed_at timestamptz,
    CHECK ((state='open') = (completed_at IS NULL))
);
CREATE TABLE blind_tickets (
    id uuid PRIMARY KEY,
    set_id uuid NOT NULL REFERENCES blind_sets(id),
    left_stand text NOT NULL,
    right_stand text NOT NULL,
    status text NOT NULL DEFAULT 'issued' CHECK (status IN ('issued','returned')),
    left_first integer CHECK (left_first IN (0,1)),
    issued_at timestamptz NOT NULL DEFAULT now(),
    expires_at timestamptz NOT NULL,
    returned_at timestamptz,
    late boolean NOT NULL DEFAULT false,
    CHECK ((status='returned') = (left_first IS NOT NULL AND returned_at IS NOT NULL))
);
CREATE TABLE bias_rankings (
    id uuid PRIMARY KEY,
    dataset_id uuid NOT NULL REFERENCES datasets(id),
    parameters jsonb NOT NULL,
    snapshot jsonb NOT NULL,
    signed_by uuid NOT NULL REFERENCES users(id),
    signed_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX blind_sets_pair ON blind_sets (dataset_id, pair_key);
CREATE INDEX blind_tickets_set ON blind_tickets (set_id);
CREATE INDEX bias_rankings_dataset ON bias_rankings (dataset_id, signed_at DESC);
