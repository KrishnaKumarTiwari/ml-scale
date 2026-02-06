"""Feature schema definitions for fraud detection."""
from dataclasses import dataclass
from typing import List, Dict, Optional
from enum import Enum


class FeatureType(Enum):
    """Feature type enumeration."""
    CATEGORICAL = "categorical"
    NUMERICAL = "numerical"
    TIMESTAMP = "timestamp"


@dataclass
class FeatureMetadata:
    """Metadata for a single feature."""
    name: str
    feature_type: FeatureType
    cardinality: Optional[int] = None  # For categorical features
    default_value: Optional[float] = None
    normalization_mean: Optional[float] = None
    normalization_std: Optional[float] = None
    description: str = ""


class FraudFeatureSchema:
    """Complete feature schema for fraud detection."""

    # User/Device Features (Field 0-9)
    USER_DEVICE_FEATURES = [
        FeatureMetadata("device_id", FeatureType.CATEGORICAL, cardinality=1000000, default_value=0),
        FeatureMetadata("user_agent_hash", FeatureType.CATEGORICAL, cardinality=10000, default_value=0),
        FeatureMetadata("ip_hash", FeatureType.CATEGORICAL, cardinality=100000, default_value=0),
        FeatureMetadata("os", FeatureType.CATEGORICAL, cardinality=20, default_value=0),
        FeatureMetadata("device_type", FeatureType.CATEGORICAL, cardinality=10, default_value=0),
        FeatureMetadata("browser", FeatureType.CATEGORICAL, cardinality=30, default_value=0),
        FeatureMetadata("language", FeatureType.CATEGORICAL, cardinality=100, default_value=0),
        FeatureMetadata("screen_resolution", FeatureType.CATEGORICAL, cardinality=50, default_value=0),
        FeatureMetadata("connection_type", FeatureType.CATEGORICAL, cardinality=5, default_value=0),
        FeatureMetadata("carrier", FeatureType.CATEGORICAL, cardinality=500, default_value=0),
    ]

    # Publisher Features (Field 10-14)
    PUBLISHER_FEATURES = [
        FeatureMetadata("publisher_id", FeatureType.CATEGORICAL, cardinality=50000, default_value=0),
        FeatureMetadata("domain_hash", FeatureType.CATEGORICAL, cardinality=100000, default_value=0),
        FeatureMetadata("app_bundle_hash", FeatureType.CATEGORICAL, cardinality=50000, default_value=0),
        FeatureMetadata("site_category", FeatureType.CATEGORICAL, cardinality=50, default_value=0),
        FeatureMetadata("publisher_tier", FeatureType.CATEGORICAL, cardinality=5, default_value=0),
    ]

    # Ad Features (Field 15-20)
    AD_FEATURES = [
        FeatureMetadata("creative_id", FeatureType.CATEGORICAL, cardinality=100000, default_value=0),
        FeatureMetadata("advertiser_id", FeatureType.CATEGORICAL, cardinality=20000, default_value=0),
        FeatureMetadata("campaign_id", FeatureType.CATEGORICAL, cardinality=50000, default_value=0),
        FeatureMetadata("ad_format", FeatureType.CATEGORICAL, cardinality=20, default_value=0),
        FeatureMetadata("ad_size", FeatureType.CATEGORICAL, cardinality=30, default_value=0),
        FeatureMetadata("ad_position", FeatureType.CATEGORICAL, cardinality=10, default_value=0),
    ]

    # Context Features (Field 21-27)
    CONTEXT_FEATURES = [
        FeatureMetadata("hour_of_day", FeatureType.CATEGORICAL, cardinality=24, default_value=0),
        FeatureMetadata("day_of_week", FeatureType.CATEGORICAL, cardinality=7, default_value=0),
        FeatureMetadata("country", FeatureType.CATEGORICAL, cardinality=250, default_value=0),
        FeatureMetadata("region", FeatureType.CATEGORICAL, cardinality=5000, default_value=0),
        FeatureMetadata("city_hash", FeatureType.CATEGORICAL, cardinality=50000, default_value=0),
        FeatureMetadata("timezone", FeatureType.CATEGORICAL, cardinality=50, default_value=0),
        FeatureMetadata("weather_condition", FeatureType.CATEGORICAL, cardinality=10, default_value=0),
    ]

    # Behavioral Features (Field 28-35)
    BEHAVIORAL_FEATURES = [
        FeatureMetadata("user_click_rate_bin", FeatureType.CATEGORICAL, cardinality=20, default_value=0),
        FeatureMetadata("user_conversion_rate_bin", FeatureType.CATEGORICAL, cardinality=20, default_value=0),
        FeatureMetadata("user_frequency_bin", FeatureType.CATEGORICAL, cardinality=20, default_value=0),
        FeatureMetadata("user_recency_bin", FeatureType.CATEGORICAL, cardinality=20, default_value=0),
        FeatureMetadata("device_click_rate_bin", FeatureType.CATEGORICAL, cardinality=20, default_value=0),
        FeatureMetadata("device_frequency_bin", FeatureType.CATEGORICAL, cardinality=20, default_value=0),
        FeatureMetadata("time_since_last_click_bin", FeatureType.CATEGORICAL, cardinality=20, default_value=0),
        FeatureMetadata("session_depth_bin", FeatureType.CATEGORICAL, cardinality=20, default_value=0),
    ]

    # Network Features (Field 36-40)
    NETWORK_FEATURES = [
        FeatureMetadata("asn", FeatureType.CATEGORICAL, cardinality=10000, default_value=0),
        FeatureMetadata("ip_reputation_score_bin", FeatureType.CATEGORICAL, cardinality=10, default_value=0),
        FeatureMetadata("is_proxy", FeatureType.CATEGORICAL, cardinality=2, default_value=0),
        FeatureMetadata("is_vpn", FeatureType.CATEGORICAL, cardinality=2, default_value=0),
        FeatureMetadata("is_datacenter", FeatureType.CATEGORICAL, cardinality=2, default_value=0),
    ]

    # Aggregate Features (Field 41-50)
    AGGREGATE_FEATURES = [
        FeatureMetadata("publisher_fraud_rate_bin", FeatureType.CATEGORICAL, cardinality=20, default_value=0),
        FeatureMetadata("device_fraud_rate_bin", FeatureType.CATEGORICAL, cardinality=20, default_value=0),
        FeatureMetadata("advertiser_fraud_rate_bin", FeatureType.CATEGORICAL, cardinality=20, default_value=0),
        FeatureMetadata("ip_fraud_rate_bin", FeatureType.CATEGORICAL, cardinality=20, default_value=0),
        FeatureMetadata("domain_fraud_rate_bin", FeatureType.CATEGORICAL, cardinality=20, default_value=0),
        FeatureMetadata("creative_ctr_bin", FeatureType.CATEGORICAL, cardinality=20, default_value=0),
        FeatureMetadata("publisher_fill_rate_bin", FeatureType.CATEGORICAL, cardinality=20, default_value=0),
        FeatureMetadata("device_unique_publishers_bin", FeatureType.CATEGORICAL, cardinality=20, default_value=0),
        FeatureMetadata("ip_unique_devices_bin", FeatureType.CATEGORICAL, cardinality=20, default_value=0),
        FeatureMetadata("click_to_conversion_time_bin", FeatureType.CATEGORICAL, cardinality=20, default_value=0),
    ]

    @classmethod
    def get_all_features(cls) -> List[FeatureMetadata]:
        """Get all features in order."""
        return (
            cls.USER_DEVICE_FEATURES +
            cls.PUBLISHER_FEATURES +
            cls.AD_FEATURES +
            cls.CONTEXT_FEATURES +
            cls.BEHAVIORAL_FEATURES +
            cls.NETWORK_FEATURES +
            cls.AGGREGATE_FEATURES
        )

    @classmethod
    def get_field_dims(cls) -> List[int]:
        """Get field dimensions for model initialization."""
        return [f.cardinality for f in cls.get_all_features()]

    @classmethod
    def get_feature_names(cls) -> List[str]:
        """Get feature names in order."""
        return [f.name for f in cls.get_all_features()]

    @classmethod
    def get_num_fields(cls) -> int:
        """Get total number of fields."""
        return len(cls.get_all_features())

    @classmethod
    def get_feature_by_name(cls, name: str) -> Optional[FeatureMetadata]:
        """Get feature metadata by name."""
        for feature in cls.get_all_features():
            if feature.name == name:
                return feature
        return None
