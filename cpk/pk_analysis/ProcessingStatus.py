from enum import Enum


class ProcessingStatus(Enum):
    """Enumeration of all possible pharmacokinetic analysis processing statuses."""

    # Initial state
    UNPROCESSED = "unprocessed"

    # Unprocessed states
    UNPROCESSED_NOT_ENOUGH_SAMPLES = "Unprocessed: Not enough samples"
    UNPROCESSED_OUTLIER_REMOVED_NOT_ENOUGH_SAMPLES = "Unprocessed: Outlier removed and not enough samples"

    # Successfully processed states
    PROCESSED_SUCCESSFULLY = "Processed successfully"
    PROCESSED_WITH_OUTLIER_REMOVED = "Processed with outlier removed"

    # Processed with quality issues
    PROCESSED_POOR_DATA_QUALITY = "Processed: poor data quality"
    PROCESSED_HIGH_UNCERTAINTY = "Processed: high uncertainty in data regression"
    PROCESSED_2C_HIGH_UNCERTAINTY_CLEARANCE = "Processed: 2-c with high uncertainty in clearance phase"
    PROCESSED_2C_CLEARANCE_SUSPECTED = "Processed: 2-c with clearance phase suspected"
    PROCESSED_ROLLBACK_TO_1C = "Processed: better rollback to 1-c"

    def __str__(self) -> str:
        """Return the string value of the enum for backward compatibility."""
        return self.value
