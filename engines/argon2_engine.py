from time import perf_counter

from argon2 import (
    PasswordHasher,
    Type,
    extract_parameters
)

from argon2.exceptions import (
    HashingError,
    InvalidHashError,
    VerificationError,
    VerifyMismatchError
)

from engines.models import (
    Argon2Config,
    HashInput,
    HashResult
)


# Base Engine Exception
class EngineError(Exception):
    pass


# Hash Computation Exception
class HashComputationError(EngineError):
    pass


# Hash Verification Exception
class HashVerificationError(EngineError):
    pass


# Argon2id Computation Engine
class Argon2Engine:

    def __init__(
        self,
        config: Argon2Config | None = None
    ) -> None:

        self._config = (
            config.model_copy(deep=True)
            if config is not None
            else Argon2Config()
        )

        self._hasher = PasswordHasher(
            time_cost=self._config.time_cost,
            memory_cost=self._config.memory_cost,
            parallelism=self._config.parallelism,
            hash_len=self._config.hash_len,
            salt_len=self._config.salt_len,
            encoding="utf-8",
            type=Type.ID
        )

    # Current Engine Configuration
    @property
    def config(self) -> Argon2Config:

        return self._config.model_copy(deep=True)

    # Real Argon2id Computation
    def hash_record(
        self,
        record: HashInput
    ) -> HashResult:

        start_time = perf_counter()

        try:

            encoded_hash = self._hasher.hash(
                record.password
            )

        except HashingError as error:

            raise HashComputationError(
                f"Hash computation failed for "
                f"record '{record.record_id}'"
            ) from error

        duration = perf_counter() - start_time

        return HashResult(
            record_id=record.record_id,
            encoded_hash=encoded_hash,
            duration_seconds=duration
        )

    # Verify Hash Parameters
    def _validate_hash_parameters(
        self,
        encoded_hash: str
    ) -> None:

        if len(encoded_hash) > 1024:
            raise HashVerificationError(
                "Encoded hash exceeds maximum length"
            )

        try:

            parameters = extract_parameters(
                encoded_hash
            )

        except (
            InvalidHashError,
            ValueError
        ) as error:

            raise HashVerificationError(
                "Invalid encoded hash"
            ) from error

        if parameters.type != Type.ID:

            raise HashVerificationError(
                "Only Argon2id hashes are supported"
            )

        if parameters.version != 19:

            raise HashVerificationError(
                "Unsupported Argon2 version"
            )

        actual_parameters = (
            parameters.time_cost,
            parameters.memory_cost,
            parameters.parallelism,
            parameters.hash_len,
            parameters.salt_len
        )

        expected_parameters = (
            self._config.time_cost,
            self._config.memory_cost,
            self._config.parallelism,
            self._config.hash_len,
            self._config.salt_len
        )

        if actual_parameters != expected_parameters:

            raise HashVerificationError(
                "Hash parameters do not match "
                "engine configuration"
            )

    # Verify Computation Result
    def verify(
        self,
        password: str,
        encoded_hash: str
    ) -> bool:

        self._validate_hash_parameters(
            encoded_hash
        )

        try:

            return self._hasher.verify(
                encoded_hash,
                password
            )

        except VerifyMismatchError:

            return False

        except (
            InvalidHashError,
            VerificationError
        ) as error:

            raise HashVerificationError(
                "Hash verification failed"
            ) from error