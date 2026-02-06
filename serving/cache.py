"""Feature cache using Redis."""
import redis
import json
from typing import Dict, Any, Optional, List
import hashlib


class FeatureCache:
    """Redis-based feature cache for low-latency feature lookup."""

    def __init__(
        self,
        host: str = 'localhost',
        port: int = 6379,
        db: int = 0,
        password: Optional[str] = None,
        default_ttl: int = 300  # 5 minutes
    ):
        """
        Args:
            host: Redis host
            port: Redis port
            db: Redis database number
            password: Redis password (optional)
            default_ttl: Default TTL in seconds
        """
        self.redis_client = redis.Redis(
            host=host,
            port=port,
            db=db,
            password=password,
            decode_responses=True
        )
        self.default_ttl = default_ttl

    def _make_key(self, prefix: str, identifier: str) -> str:
        """Create cache key."""
        return f"fraud_detection:{prefix}:{identifier}"

    def get_aggregate_features(self, entity_type: str, entity_id: str) -> Optional[Dict[str, float]]:
        """
        Get aggregate features for an entity.

        Args:
            entity_type: Type of entity (device, publisher, ip, etc.)
            entity_id: Entity identifier

        Returns:
            Dictionary of aggregate features or None if not cached
        """
        key = self._make_key(f"agg:{entity_type}", entity_id)

        try:
            data = self.redis_client.get(key)
            if data:
                return json.loads(data)
        except Exception as e:
            print(f"Cache get error: {e}")

        return None

    def set_aggregate_features(
        self,
        entity_type: str,
        entity_id: str,
        features: Dict[str, float],
        ttl: Optional[int] = None
    ):
        """
        Cache aggregate features for an entity.

        Args:
            entity_type: Type of entity
            entity_id: Entity identifier
            features: Feature dictionary
            ttl: TTL in seconds (uses default if not specified)
        """
        key = self._make_key(f"agg:{entity_type}", entity_id)
        ttl = ttl or self.default_ttl

        try:
            self.redis_client.setex(
                key,
                ttl,
                json.dumps(features)
            )
        except Exception as e:
            print(f"Cache set error: {e}")

    def get_batch_aggregate_features(
        self,
        entity_type: str,
        entity_ids: List[str]
    ) -> Dict[str, Optional[Dict[str, float]]]:
        """
        Get aggregate features for multiple entities in batch.

        Args:
            entity_type: Type of entity
            entity_ids: List of entity identifiers

        Returns:
            Dictionary mapping entity_id to features (or None if not cached)
        """
        keys = [self._make_key(f"agg:{entity_type}", eid) for eid in entity_ids]

        try:
            values = self.redis_client.mget(keys)
            result = {}

            for entity_id, value in zip(entity_ids, values):
                if value:
                    result[entity_id] = json.loads(value)
                else:
                    result[entity_id] = None

            return result
        except Exception as e:
            print(f"Cache batch get error: {e}")
            return {eid: None for eid in entity_ids}

    def get_fraud_score(self, request_hash: str) -> Optional[float]:
        """
        Get cached fraud score for a request.

        Args:
            request_hash: Hash of request features

        Returns:
            Fraud score or None if not cached
        """
        key = self._make_key("score", request_hash)

        try:
            score = self.redis_client.get(key)
            if score:
                return float(score)
        except Exception as e:
            print(f"Cache get error: {e}")

        return None

    def set_fraud_score(
        self,
        request_hash: str,
        score: float,
        ttl: int = 60  # Short TTL for fraud scores
    ):
        """
        Cache fraud score for a request.

        Args:
            request_hash: Hash of request features
            score: Fraud probability score
            ttl: TTL in seconds
        """
        key = self._make_key("score", request_hash)

        try:
            self.redis_client.setex(key, ttl, str(score))
        except Exception as e:
            print(f"Cache set error: {e}")

    def increment_counter(self, counter_name: str, entity_id: str, window: int = 60) -> int:
        """
        Increment and return counter value (for rate limiting).

        Args:
            counter_name: Name of counter
            entity_id: Entity identifier
            window: Time window in seconds

        Returns:
            Current counter value
        """
        key = self._make_key(f"counter:{counter_name}", entity_id)

        try:
            pipe = self.redis_client.pipeline()
            pipe.incr(key)
            pipe.expire(key, window)
            results = pipe.execute()
            return results[0]
        except Exception as e:
            print(f"Counter increment error: {e}")
            return 0

    def get_counter(self, counter_name: str, entity_id: str) -> int:
        """
        Get counter value.

        Args:
            counter_name: Name of counter
            entity_id: Entity identifier

        Returns:
            Counter value
        """
        key = self._make_key(f"counter:{counter_name}", entity_id)

        try:
            value = self.redis_client.get(key)
            return int(value) if value else 0
        except Exception as e:
            print(f"Counter get error: {e}")
            return 0

    def is_blacklisted(self, entity_type: str, entity_id: str) -> bool:
        """
        Check if entity is blacklisted.

        Args:
            entity_type: Type of entity (ip, device, etc.)
            entity_id: Entity identifier

        Returns:
            True if blacklisted
        """
        key = self._make_key(f"blacklist:{entity_type}", entity_id)

        try:
            return self.redis_client.exists(key) > 0
        except Exception as e:
            print(f"Blacklist check error: {e}")
            return False

    def add_to_blacklist(self, entity_type: str, entity_id: str, ttl: int = 86400):
        """
        Add entity to blacklist.

        Args:
            entity_type: Type of entity
            entity_id: Entity identifier
            ttl: TTL in seconds (default 24 hours)
        """
        key = self._make_key(f"blacklist:{entity_type}", entity_id)

        try:
            self.redis_client.setex(key, ttl, "1")
        except Exception as e:
            print(f"Blacklist add error: {e}")

    def is_whitelisted(self, entity_type: str, entity_id: str) -> bool:
        """
        Check if entity is whitelisted.

        Args:
            entity_type: Type of entity
            entity_id: Entity identifier

        Returns:
            True if whitelisted
        """
        key = self._make_key(f"whitelist:{entity_type}", entity_id)

        try:
            return self.redis_client.exists(key) > 0
        except Exception as e:
            print(f"Whitelist check error: {e}")
            return False

    def add_to_whitelist(self, entity_type: str, entity_id: str, ttl: Optional[int] = None):
        """
        Add entity to whitelist.

        Args:
            entity_type: Type of entity
            entity_id: Entity identifier
            ttl: TTL in seconds (None for no expiration)
        """
        key = self._make_key(f"whitelist:{entity_type}", entity_id)

        try:
            if ttl:
                self.redis_client.setex(key, ttl, "1")
            else:
                self.redis_client.set(key, "1")
        except Exception as e:
            print(f"Whitelist add error: {e}")

    @staticmethod
    def hash_request(data: Dict[str, Any]) -> str:
        """
        Create hash of request for caching.

        Args:
            data: Request data

        Returns:
            Hash string
        """
        # Use stable subset of features for hashing
        key_features = [
            data.get('device_id', ''),
            data.get('ip_address', ''),
            data.get('publisher_id', ''),
            data.get('creative_id', ''),
            data.get('timestamp', 0) // 60  # Round to minute
        ]

        hash_input = '|'.join(str(f) for f in key_features)
        return hashlib.md5(hash_input.encode()).hexdigest()

    def health_check(self) -> bool:
        """
        Check if Redis is healthy.

        Returns:
            True if healthy
        """
        try:
            return self.redis_client.ping()
        except Exception as e:
            print(f"Health check failed: {e}")
            return False
