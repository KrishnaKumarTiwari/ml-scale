"""Feature engineering pipeline for fraud detection."""
import numpy as np
import pandas as pd
import hashlib
from typing import Dict, List, Any, Optional
from datetime import datetime
from .schema import FraudFeatureSchema, FeatureType


class FeatureHasher:
    """Hash-based feature encoding for high-cardinality features."""

    @staticmethod
    def hash_string(s: str, num_buckets: int) -> int:
        """Hash string to bucket index."""
        if not s or pd.isna(s):
            return 0
        hash_val = int(hashlib.md5(str(s).encode()).hexdigest(), 16)
        return hash_val % num_buckets

    @staticmethod
    def hash_categorical(value: Any, num_buckets: int, default: int = 0) -> int:
        """Hash categorical value to bucket index."""
        if value is None or pd.isna(value):
            return default
        return FeatureHasher.hash_string(str(value), num_buckets)


class NumericalBinner:
    """Bin numerical features into categorical buckets."""

    @staticmethod
    def bin_by_percentile(values: np.ndarray, num_bins: int = 20) -> np.ndarray:
        """Bin values by percentiles."""
        return pd.qcut(values, q=num_bins, labels=False, duplicates='drop')

    @staticmethod
    def bin_uniform(values: np.ndarray, num_bins: int = 20) -> np.ndarray:
        """Bin values uniformly."""
        return pd.cut(values, bins=num_bins, labels=False, duplicates='drop')

    @staticmethod
    def bin_rate(rate: float, num_bins: int = 20) -> int:
        """Bin a rate value [0, 1] into discrete buckets."""
        if pd.isna(rate) or rate < 0:
            return 0
        rate = min(rate, 1.0)
        return min(int(rate * num_bins), num_bins - 1)

    @staticmethod
    def bin_log_scale(value: float, num_bins: int = 20, base: float = 10.0) -> int:
        """Bin value on log scale."""
        if pd.isna(value) or value <= 0:
            return 0
        log_val = np.log(value + 1) / np.log(base)
        return min(int(log_val * num_bins / 10), num_bins - 1)


class FraudFeatureEngineer:
    """Feature engineering pipeline for fraud detection."""

    def __init__(self):
        self.schema = FraudFeatureSchema()
        self.feature_names = self.schema.get_feature_names()
        self.num_fields = self.schema.get_num_fields()

    def extract_features(self, raw_data: Dict[str, Any]) -> np.ndarray:
        """
        Extract features from raw input data.

        Args:
            raw_data: Dictionary with raw feature values

        Returns:
            numpy array of shape (num_fields,) with encoded feature indices
        """
        features = np.zeros(self.num_fields, dtype=np.int32)

        idx = 0

        # User/Device Features (0-9)
        features[idx] = self._hash_feature(raw_data.get('device_id'), 1000000)
        idx += 1
        features[idx] = self._hash_feature(raw_data.get('user_agent'), 10000)
        idx += 1
        features[idx] = self._hash_feature(raw_data.get('ip_address'), 100000)
        idx += 1
        features[idx] = self._encode_categorical(raw_data.get('os'), 20)
        idx += 1
        features[idx] = self._encode_categorical(raw_data.get('device_type'), 10)
        idx += 1
        features[idx] = self._encode_categorical(raw_data.get('browser'), 30)
        idx += 1
        features[idx] = self._encode_categorical(raw_data.get('language'), 100)
        idx += 1
        features[idx] = self._hash_feature(raw_data.get('screen_resolution'), 50)
        idx += 1
        features[idx] = self._encode_categorical(raw_data.get('connection_type'), 5)
        idx += 1
        features[idx] = self._encode_categorical(raw_data.get('carrier'), 500)
        idx += 1

        # Publisher Features (10-14)
        features[idx] = self._encode_categorical(raw_data.get('publisher_id'), 50000)
        idx += 1
        features[idx] = self._hash_feature(raw_data.get('domain'), 100000)
        idx += 1
        features[idx] = self._hash_feature(raw_data.get('app_bundle'), 50000)
        idx += 1
        features[idx] = self._encode_categorical(raw_data.get('site_category'), 50)
        idx += 1
        features[idx] = self._encode_categorical(raw_data.get('publisher_tier'), 5)
        idx += 1

        # Ad Features (15-20)
        features[idx] = self._encode_categorical(raw_data.get('creative_id'), 100000)
        idx += 1
        features[idx] = self._encode_categorical(raw_data.get('advertiser_id'), 20000)
        idx += 1
        features[idx] = self._encode_categorical(raw_data.get('campaign_id'), 50000)
        idx += 1
        features[idx] = self._encode_categorical(raw_data.get('ad_format'), 20)
        idx += 1
        features[idx] = self._encode_categorical(raw_data.get('ad_size'), 30)
        idx += 1
        features[idx] = self._encode_categorical(raw_data.get('ad_position'), 10)
        idx += 1

        # Context Features (21-27)
        timestamp = raw_data.get('timestamp', datetime.now().timestamp())
        dt = datetime.fromtimestamp(timestamp) if isinstance(timestamp, (int, float)) else timestamp
        features[idx] = dt.hour
        idx += 1
        features[idx] = dt.weekday()
        idx += 1
        features[idx] = self._encode_categorical(raw_data.get('country'), 250)
        idx += 1
        features[idx] = self._hash_feature(raw_data.get('region'), 5000)
        idx += 1
        features[idx] = self._hash_feature(raw_data.get('city'), 50000)
        idx += 1
        features[idx] = self._encode_categorical(raw_data.get('timezone'), 50)
        idx += 1
        features[idx] = self._encode_categorical(raw_data.get('weather_condition'), 10)
        idx += 1

        # Behavioral Features (28-35) - from feature store
        features[idx] = NumericalBinner.bin_rate(raw_data.get('user_click_rate', 0.0), 20)
        idx += 1
        features[idx] = NumericalBinner.bin_rate(raw_data.get('user_conversion_rate', 0.0), 20)
        idx += 1
        features[idx] = NumericalBinner.bin_log_scale(raw_data.get('user_frequency', 0), 20)
        idx += 1
        features[idx] = NumericalBinner.bin_log_scale(raw_data.get('user_recency', 0), 20)
        idx += 1
        features[idx] = NumericalBinner.bin_rate(raw_data.get('device_click_rate', 0.0), 20)
        idx += 1
        features[idx] = NumericalBinner.bin_log_scale(raw_data.get('device_frequency', 0), 20)
        idx += 1
        features[idx] = NumericalBinner.bin_log_scale(raw_data.get('time_since_last_click', 0), 20)
        idx += 1
        features[idx] = NumericalBinner.bin_log_scale(raw_data.get('session_depth', 0), 20)
        idx += 1

        # Network Features (36-40)
        features[idx] = self._encode_categorical(raw_data.get('asn'), 10000)
        idx += 1
        features[idx] = NumericalBinner.bin_rate(raw_data.get('ip_reputation_score', 0.5), 10)
        idx += 1
        features[idx] = int(bool(raw_data.get('is_proxy', False)))
        idx += 1
        features[idx] = int(bool(raw_data.get('is_vpn', False)))
        idx += 1
        features[idx] = int(bool(raw_data.get('is_datacenter', False)))
        idx += 1

        # Aggregate Features (41-50) - from feature store
        features[idx] = NumericalBinner.bin_rate(raw_data.get('publisher_fraud_rate', 0.0), 20)
        idx += 1
        features[idx] = NumericalBinner.bin_rate(raw_data.get('device_fraud_rate', 0.0), 20)
        idx += 1
        features[idx] = NumericalBinner.bin_rate(raw_data.get('advertiser_fraud_rate', 0.0), 20)
        idx += 1
        features[idx] = NumericalBinner.bin_rate(raw_data.get('ip_fraud_rate', 0.0), 20)
        idx += 1
        features[idx] = NumericalBinner.bin_rate(raw_data.get('domain_fraud_rate', 0.0), 20)
        idx += 1
        features[idx] = NumericalBinner.bin_rate(raw_data.get('creative_ctr', 0.0), 20)
        idx += 1
        features[idx] = NumericalBinner.bin_rate(raw_data.get('publisher_fill_rate', 0.0), 20)
        idx += 1
        features[idx] = NumericalBinner.bin_log_scale(raw_data.get('device_unique_publishers', 0), 20)
        idx += 1
        features[idx] = NumericalBinner.bin_log_scale(raw_data.get('ip_unique_devices', 0), 20)
        idx += 1
        features[idx] = NumericalBinner.bin_log_scale(raw_data.get('click_to_conversion_time', 0), 20)

        return features

    def extract_batch_features(self, raw_data_list: List[Dict[str, Any]]) -> np.ndarray:
        """
        Extract features for a batch of samples.

        Args:
            raw_data_list: List of raw data dictionaries

        Returns:
            numpy array of shape (batch_size, num_fields)
        """
        features = np.zeros((len(raw_data_list), self.num_fields), dtype=np.int32)
        for i, raw_data in enumerate(raw_data_list):
            features[i] = self.extract_features(raw_data)
        return features

    def _hash_feature(self, value: Any, num_buckets: int) -> int:
        """Hash feature value."""
        return FeatureHasher.hash_categorical(value, num_buckets)

    def _encode_categorical(self, value: Any, num_buckets: int) -> int:
        """Encode categorical feature."""
        if value is None or pd.isna(value):
            return 0
        if isinstance(value, (int, np.integer)):
            return int(value) % num_buckets
        return FeatureHasher.hash_categorical(value, num_buckets)
