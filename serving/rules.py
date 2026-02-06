"""Rule-based pre-filtering for fast fraud detection."""
from typing import Dict, Any, Optional, Set
import re
from datetime import datetime


class FraudRuleEngine:
    """Rule-based fraud detection engine for fast filtering."""

    def __init__(self):
        """Initialize rule engine with blacklists and whitelists."""
        # In production, load from database/cache
        self.ip_blacklist: Set[str] = set()
        self.device_blacklist: Set[str] = set()
        self.publisher_whitelist: Set[str] = set()
        self.advertiser_whitelist: Set[str] = set()

        # Rate limit trackers (in production, use Redis)
        self.request_tracker: Dict[str, list] = {}

    def is_whitelisted(self, data: Dict[str, Any]) -> bool:
        """
        Check if request is from whitelisted source.

        Args:
            data: Request data

        Returns:
            True if whitelisted (bypass ML model)
        """
        publisher_id = data.get('publisher_id')
        advertiser_id = data.get('advertiser_id')

        # Check publisher whitelist
        if publisher_id and publisher_id in self.publisher_whitelist:
            return True

        # Check advertiser whitelist
        if advertiser_id and advertiser_id in self.advertiser_whitelist:
            return True

        return False

    def is_blacklisted(self, data: Dict[str, Any]) -> bool:
        """
        Check if request is from blacklisted source.

        Args:
            data: Request data

        Returns:
            True if blacklisted (immediately flag as fraud)
        """
        ip_address = data.get('ip_address')
        device_id = data.get('device_id')

        # Check IP blacklist
        if ip_address and ip_address in self.ip_blacklist:
            return True

        # Check device blacklist
        if device_id and device_id in self.device_blacklist:
            return True

        return False

    def check_impossible_patterns(self, data: Dict[str, Any]) -> Optional[str]:
        """
        Check for physically impossible patterns.

        Args:
            data: Request data

        Returns:
            Reason string if fraud detected, None otherwise
        """
        # Check for impossible click speed (< 100ms between clicks)
        time_since_last_click = data.get('time_since_last_click', float('inf'))
        if 0 < time_since_last_click < 0.1:  # Less than 100ms
            return "impossible_click_speed"

        # Check for malformed user agent
        user_agent = data.get('user_agent', '')
        if user_agent and len(user_agent) < 10:
            return "malformed_user_agent"

        # Check for suspicious device/browser combinations
        os = data.get('os', '').lower()
        browser = data.get('browser', '').lower()

        if 'ios' in os and 'chrome' in browser:  # iOS doesn't have real Chrome
            return "impossible_device_browser"

        # Check for unrealistic conversion time (too fast)
        click_to_conversion = data.get('click_to_conversion_time', float('inf'))
        if 0 < click_to_conversion < 1:  # Less than 1 second
            return "impossible_conversion_speed"

        return None

    def check_rate_limits(self, data: Dict[str, Any], window_seconds: int = 60) -> Optional[str]:
        """
        Check for rate limit violations.

        Args:
            data: Request data
            window_seconds: Time window for rate limiting

        Returns:
            Reason string if rate limit exceeded, None otherwise
        """
        device_id = data.get('device_id')
        ip_address = data.get('ip_address')
        timestamp = data.get('timestamp', datetime.now().timestamp())

        # Device-based rate limiting
        if device_id:
            key = f"device:{device_id}"
            if self._check_rate(key, timestamp, window_seconds, max_requests=100):
                return "device_rate_limit"

        # IP-based rate limiting
        if ip_address:
            key = f"ip:{ip_address}"
            if self._check_rate(key, timestamp, window_seconds, max_requests=1000):
                return "ip_rate_limit"

        # Publisher-based rate limiting (protect against publisher fraud)
        publisher_id = data.get('publisher_id')
        if publisher_id:
            key = f"publisher:{publisher_id}"
            if self._check_rate(key, timestamp, window_seconds, max_requests=10000):
                return "publisher_rate_limit"

        return None

    def _check_rate(
        self,
        key: str,
        timestamp: float,
        window_seconds: int,
        max_requests: int
    ) -> bool:
        """
        Check if rate limit is exceeded.

        Args:
            key: Tracking key
            timestamp: Current timestamp
            window_seconds: Time window
            max_requests: Maximum requests allowed in window

        Returns:
            True if rate limit exceeded
        """
        # In production, use Redis sliding window
        if key not in self.request_tracker:
            self.request_tracker[key] = []

        # Remove old timestamps
        cutoff = timestamp - window_seconds
        self.request_tracker[key] = [
            ts for ts in self.request_tracker[key] if ts > cutoff
        ]

        # Add current timestamp
        self.request_tracker[key].append(timestamp)

        # Check if limit exceeded
        return len(self.request_tracker[key]) > max_requests

    def check_high_risk_indicators(self, data: Dict[str, Any]) -> Optional[str]:
        """
        Check for high-risk fraud indicators.

        Args:
            data: Request data

        Returns:
            Reason string if high risk detected, None otherwise
        """
        # Check for datacenter IP
        if data.get('is_datacenter'):
            return "datacenter_ip"

        # Check for known proxy/VPN with suspicious behavior
        if data.get('is_proxy') or data.get('is_vpn'):
            # If using proxy AND has other suspicious signals
            if data.get('device_fraud_rate', 0) > 0.5:
                return "proxy_with_high_fraud_rate"

        # Check for device with very high fraud rate
        device_fraud_rate = data.get('device_fraud_rate', 0)
        if device_fraud_rate > 0.8:
            return "device_high_fraud_rate"

        # Check for publisher with very high fraud rate
        publisher_fraud_rate = data.get('publisher_fraud_rate', 0)
        if publisher_fraud_rate > 0.8:
            return "publisher_high_fraud_rate"

        return None

    def evaluate(self, data: Dict[str, Any]) -> tuple:
        """
        Evaluate request with rule engine.

        Args:
            data: Request data

        Returns:
            (decision, reason)
            - decision: 'allow' (pass to ML), 'block' (fraud), 'bypass' (known good)
            - reason: Explanation string
        """
        # Check whitelist first (fast path for known good traffic)
        if self.is_whitelisted(data):
            return 'bypass', 'whitelisted'

        # Check blacklist (fast rejection)
        if self.is_blacklisted(data):
            return 'block', 'blacklisted'

        # Check impossible patterns
        reason = self.check_impossible_patterns(data)
        if reason:
            return 'block', reason

        # Check rate limits
        reason = self.check_rate_limits(data)
        if reason:
            return 'block', reason

        # Check high-risk indicators
        reason = self.check_high_risk_indicators(data)
        if reason:
            return 'block', reason

        # Pass to ML model
        return 'allow', 'requires_ml_evaluation'

    def add_to_blacklist(self, ip: str = None, device_id: str = None):
        """Add entry to blacklist."""
        if ip:
            self.ip_blacklist.add(ip)
        if device_id:
            self.device_blacklist.add(device_id)

    def add_to_whitelist(self, publisher_id: str = None, advertiser_id: str = None):
        """Add entry to whitelist."""
        if publisher_id:
            self.publisher_whitelist.add(publisher_id)
        if advertiser_id:
            self.advertiser_whitelist.add(advertiser_id)
