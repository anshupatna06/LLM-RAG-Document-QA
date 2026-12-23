
from agent.session import SessionRecord


class InMemorySessionRepository:
    """
    In-memory repository for authenticated User sessions.

    Responsibilities:
    - Store SessionRecord instances.
    - Maintain unique session IDs and token hashes.
    - Retrieve sessions efficiently.
    - Protect immutable session identity and lifecycle data.
    """

    def __init__(self):
        self._records: dict[str, SessionRecord] = {}
        self._token_hash_index: dict[str, str] = {}

    def add(self, session: SessionRecord) -> SessionRecord:
        if not isinstance(session, SessionRecord):
            raise TypeError("session must be a SessionRecord.")

        if session.session_id in self._records:
            raise ValueError(
                f"Session '{session.session_id}' already exists."
            )

        if session.token_hash in self._token_hash_index:
            raise ValueError("Token hash already belongs to another session.")

        self._records[session.session_id] = session
        self._token_hash_index[session.token_hash] = session.session_id

        return session

    def get_by_id(self, session_id: str) -> SessionRecord | None:
        if not isinstance(session_id, str):
            raise TypeError("session_id must be a string.")

        return self._records.get(session_id)

    def get_by_token_hash(
        self,
        token_hash: str,
    ) -> SessionRecord | None:
        if not isinstance(token_hash, str):
            raise TypeError("token_hash must be a string.")

        session_id = self._token_hash_index.get(token_hash)

        if session_id is None:
            return None

        return self._records.get(session_id)

    def list_by_user(self, user_id: str) -> list[SessionRecord]:
        if not isinstance(user_id, str):
            raise TypeError("user_id must be a string.")

        return [
            session
            for session in self._records.values()
            if session.user_id == user_id
        ]

    def update(self, session: SessionRecord) -> SessionRecord:
        if not isinstance(session, SessionRecord):
            raise TypeError("session must be a SessionRecord.")

        existing = self._records.get(session.session_id)

        if existing is None:
            raise KeyError(
                f"Session '{session.session_id}' does not exist."
            )

        # Identity and absolute lifetime cannot change.
        immutable_fields = (
            "session_id",
            "user_id",
            "token_hash",
            "created_at",
            "expires_at",
        )

        for field in immutable_fields:
            if getattr(existing, field) != getattr(session, field):
                raise ValueError(
                    f"Session field '{field}' cannot be changed."
                )

        # A revoked session cannot be reactivated or re-revoked
        # with a different timestamp.
        if (
            existing.revoked_at is not None
            and session.revoked_at != existing.revoked_at
        ):
            raise ValueError(
                "A revoked session cannot have its revocation changed."
            )

        # Activity timestamps must move forward, never backward.
        if session.last_activity_at < existing.last_activity_at:
            raise ValueError(
                "last_activity_at cannot move backwards."
            )

        self._records[session.session_id] = session

        return session
