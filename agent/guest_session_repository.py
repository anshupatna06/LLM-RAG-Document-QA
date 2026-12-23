from agent.guest_session_record import GuestSessionRecord


class InMemoryGuestSessionRepository:
    """
    In-memory repository for temporary Guest sessions.

    Responsibilities:
    - Store GuestSessionRecord instances.
    - Maintain unique guest session IDs and token hashes.
    - Retrieve sessions efficiently.
    - Enforce tenant-scoped retrieval.
    - Protect immutable session identity and lifecycle data.
    """

    def __init__(self):
        self._records: dict[str, GuestSessionRecord] = {}
        self._token_hash_index: dict[str, str] = {}

    def add(
        self,
        session: GuestSessionRecord,
    ) -> GuestSessionRecord:
        if not isinstance(session, GuestSessionRecord):
            raise TypeError(
                "session must be a GuestSessionRecord."
            )

        if session.guest_session_id in self._records:
            raise ValueError(
                f"Guest session '{session.guest_session_id}' already exists."
            )

        if session.token_hash in self._token_hash_index:
            raise ValueError(
                "Token hash already belongs to another guest session."
            )

        self._records[session.guest_session_id] = session
        self._token_hash_index[session.token_hash] = (
            session.guest_session_id
        )

        return session

    def get_by_id(
        self,
        guest_session_id: str,
        business_id: str,
        client_id: str,
    ) -> GuestSessionRecord | None:
        if not isinstance(guest_session_id, str):
            raise TypeError(
                "guest_session_id must be a string."
            )

        if not isinstance(business_id, str):
            raise TypeError("business_id must be a string.")

        if not isinstance(client_id, str):
            raise TypeError("client_id must be a string.")

        session = self._records.get(guest_session_id)

        if session is None:
            return None

        # Do not return a session belonging to another tenant.
        if (
            session.business_id != business_id
            or session.client_id != client_id
        ):
            return None

        return session

    def get_by_token_hash(
        self,
        token_hash: str,
    ) -> GuestSessionRecord | None:
        if not isinstance(token_hash, str):
            raise TypeError("token_hash must be a string.")

        guest_session_id = self._token_hash_index.get(token_hash)

        if guest_session_id is None:
            return None

        return self._records.get(guest_session_id)

    def update(
        self,
        session: GuestSessionRecord,
        *,
        guest_session_id: str,
    ) -> GuestSessionRecord:
        if not isinstance(session, GuestSessionRecord):
            raise TypeError(
                "session must be a GuestSessionRecord."
            )

        existing = self._records.get(guest_session_id)

        if existing is None:
            raise KeyError(
                f"Guest session '{guest_session_id}' does not exist."
            )

        if session.guest_session_id != existing.guest_session_id:
            raise ValueError(
                "Guest session field 'guest_session_id' cannot be changed."
            )

        # Identity, tenant, target, token, and absolute lifetime
        # cannot change after session creation.
        immutable_fields = (
            "guest_session_id",
            "business_id",
            "client_id",
            "token_hash",
            "room_id",
            "location_id",
            "created_at",
            "expires_at",
        )

        for field in immutable_fields:
            if getattr(existing, field) != getattr(session, field):
                raise ValueError(
                    f"Guest session field '{field}' cannot be changed."
                )

        # A revoked session cannot be reactivated or re-revoked
        # with a different timestamp.
        if (
            existing.revoked_at is not None
            and session.revoked_at != existing.revoked_at
        ):
            raise ValueError(
                "A revoked guest session cannot have its revocation changed."
            )

        # Activity timestamps must move forward, never backward.
        if session.last_activity_at < existing.last_activity_at:
            raise ValueError(
                "last_activity_at cannot move backwards."
            )

        self._records[session.guest_session_id] = session

        return session