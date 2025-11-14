from abc import ABC, abstractmethod
from operator import attrgetter
from typing import List, Optional, Union

import numpy as np
import pandas as pd

from ..pk_results.EvCpkResult import EvCpkResult
from ..pk_results.IvCpkResult import IvCpkResult
from .ProcessingStatus import ProcessingStatus
from .Sample import Sample


# Constants
MIN_CONCENTRATION = 1e-10
MIN_SAMPLES_REQUIRED = 5
DEFAULT_OUTLIER_RATIO_THRESHOLD = 3
NUMERICAL_STABILITY_DELTA = 1e-12  # to improve numerical stability


class PkAnalysis(ABC):
    """Abstract base class for pharmacokinetic compartmental analysis.
    
    Provides common functionality for both intravenous (IV) and extravascular (EV)
    pharmacokinetic analysis. Implements regression fitting, outlier detection,
    and result processing for one- and two-compartment models.
    """

    def __init__(self, dose: float) -> None:
        """Initialize pharmacokinetic analysis.
        
        Args:
            dose: Administered dose in mg/kg
        """
        self.dose: float = dose
        self.parent_weight: Optional[float] = None
        self.best_model: Optional[str] = None
        self.samples: List[Sample] = []
        self.results: List[Union[IvCpkResult, EvCpkResult]] = []
        self.with_outliers: bool = False
        self.processing_status: str = ProcessingStatus.UNPROCESSED.value
        self.params_with_high_uncertainty: List[str] = []

        # Numpy arrays for efficient computation
        self.np_times: Optional[np.ndarray] = None
        self.np_concentrations: Optional[np.ndarray] = None
        
        # Lists for time and concentration data
        self.times: Optional[List[float]] = None
        self.concentrations: Optional[List[float]] = None

    @classmethod
    def from_df(cls, samples_df: pd.DataFrame, dose: float, parent_weight: float):
        """Create PkAnalysis instance from DataFrame.
        
        Args:
            samples_df: DataFrame with 'sample_time' (hr) and 'concentration' (μM) columns
            dose: Administered dose in mg/kg
            parent_weight: Molecular weight of parent compound in g/mol
            
        Returns:
            PkAnalysis instance initialized with sample data
            
        Raises:
            ValueError: If input parameters are invalid
        """
        validate_study_parameters(samples_df, dose, parent_weight)
        samples = get_samples_from_df(samples_df)
        instance = cls(dose)
        instance.samples = samples
        instance.parent_weight = parent_weight
        return instance

    @property
    @abstractmethod
    def is_iv(self) -> bool:
        """Return True if this is an intravenous analysis."""
        pass

    @abstractmethod
    def run_comp_regression(self) -> None:
        """Run compartmental regression analysis."""
        pass

    @abstractmethod
    def calculate_params_with_high_uncertainty(self) -> None:
        """Identify parameters with high uncertainty."""
        pass

    @abstractmethod
    def calculate_expected_one_comp_conc(self, time: float) -> Optional[float]:
        """Calculate expected concentration at given time for one-compartment model."""
        pass

    @abstractmethod
    def calculate_expected_two_comp_conc(self, time: float) -> Optional[float]:
        """Calculate expected concentration at given time for two-compartment model."""
        pass

    def get_samples_dataframe(self) -> pd.DataFrame:
        """Return sample level results as a pandas DataFrame.
        
        Each row corresponds to a sample with the observed values, model
        expectations and residuals (observed - expected).
        
        Returns:
            DataFrame with columns:
                sample_order, sample_time, concentration,
                expected_one_comp_conc, expected_two_comp_conc,
                one_comp_residual, two_comp_residual
        """
        if not self.samples:
            return pd.DataFrame(columns=[
                'sample_order', 'sample_time', 'concentration',
                'expected_one_comp_conc', 'expected_two_comp_conc',
                'one_comp_residual', 'two_comp_residual'
            ])
        data = []
        for s in self.samples:
            data.append({
                'sample_order': s.sample_order,
                'sample_time': s.sample_time,
                'concentration': s.concentration,
                'expected_one_comp_conc': s.expected_one_comp_conc,
                'expected_two_comp_conc': s.expected_two_comp_conc,
                'one_comp_residual': s.one_comp_residual,
                'two_comp_residual': s.two_comp_residual
            })
        return pd.DataFrame(data)

    def get_best_model(self) -> str:
        """Determine the best model based on AICc criterion.
        
        Returns:
            Model name ('one_comp' or 'two_comp') with lowest AICc
        """
        best_result = min(self.results, key=attrgetter('aicc'))
        return best_result.model

    def get_result_by_model(self, model: str) -> Union[IvCpkResult, EvCpkResult]:
        """Get CPK result for a specified model.
        
        Args:
            model: Model name ('one_comp' or 'two_comp')
            
        Returns:
            Regression result for the specified model
            
        Raises:
            StopIteration: If model not found in results
        """
        return next(result for result in self.results if result.model == model)

    def run_pk_analysis(self) -> None:
        """
        1. Initialize study data
        2. Validate minimum requirements
        3. Run compartmental regression
        4. Select best model
        5. Calculate expected concentrations and residuals
        6. Detect outliers and reprocess if needed
        7. Update processing status
        """
        self.init_study()
        
        if not self._is_study_valid():
            return
            
        self.run_comp_regression()
        self.best_model = self.get_best_model()
        self._update_expected_conc_and_residuals()
        self.calculate_params_with_high_uncertainty()
        
        if self._was_outlier_detected_and_removed():
            self.with_outliers = True
            self.run_pk_analysis()  # Recursive reprocessing
            return
            
        self._update_processing_status()

    def init_study(self) -> None:
        """Initialize study data arrays and reset analysis state.
        
        Filters out zero concentrations and prepares data for regression.
        """
        valid_samples = [s for s in self.samples if s.concentration > MIN_CONCENTRATION]
        
        self.times = [sample.sample_time for sample in valid_samples]
        self.concentrations = [sample.concentration for sample in valid_samples]
        
        # Convert to numpy arrays for efficient computation
        self.np_times = np.array(self.times, dtype=float)
        self.np_concentrations = np.array(self.concentrations)
        
        # Reset analysis state for recursive executions
        self.results = []
        self.best_model = None

    def _update_expected_conc_and_residuals(self) -> None:
        """Update expected concentrations and residuals for all samples."""
        for sample in self.samples:
            sample.expected_one_comp_conc = self.calculate_expected_one_comp_conc(sample.sample_time)
            sample.expected_two_comp_conc = self.calculate_expected_two_comp_conc(sample.sample_time)

            # Calculate residuals (observed - predicted)
            if sample.expected_one_comp_conc is not None:
                sample.one_comp_residual = sample.concentration - sample.expected_one_comp_conc
            else:
                sample.one_comp_residual = None
                
            if sample.expected_two_comp_conc is not None:
                sample.two_comp_residual = sample.concentration - sample.expected_two_comp_conc
            else:
                sample.two_comp_residual = None

    def _is_study_valid(self) -> bool:
        """Check if study has sufficient data for analysis.
        
        Returns:
            True if study meets minimum requirements for analysis
        """
        min_samples = MIN_SAMPLES_REQUIRED
        current_samples = len(self.concentrations) if self.concentrations else 0
        
        if current_samples < min_samples:
            if self.with_outliers:
                self.processing_status = ProcessingStatus.UNPROCESSED_OUTLIER_REMOVED_NOT_ENOUGH_SAMPLES.value
            else:
                self.processing_status = ProcessingStatus.UNPROCESSED_NOT_ENOUGH_SAMPLES.value
            return False
            
        return True

    def _was_outlier_detected_and_removed(self, ratio_threshold: float = DEFAULT_OUTLIER_RATIO_THRESHOLD) -> bool:
        """Detect and remove outliers based on prediction residuals.
        
        Args:
            ratio_threshold: Maximum allowed ratio between observed and predicted values
            
        Returns:
            True if outlier was detected and removed
        """
        if not self.params_with_high_uncertainty:
            return False
            
        max_ratio = 1
        max_idx = len(self.samples) - 1
        
        # Find sample with highest prediction error ratio
        for idx, sample in enumerate(self.samples[:]):
            if self._should_check_sample_for_outlier(sample):
                ratio = self._calculate_prediction_ratio(sample)
                if ratio > max_ratio:
                    max_ratio = ratio
                    max_idx = idx

        if max_ratio > ratio_threshold:  # outlier detected
            self.samples.pop(max_idx)
            return True
        return False

    def _should_check_sample_for_outlier(self, sample: Sample) -> bool:
        """Determine if sample should be checked for outlier status.
        
        Args:
            sample: Sample to evaluate
            
        Returns:
            True if sample should be checked for outlier status
        """
        # Skip samples without expected concentrations
        if not self.is_iv and (sample.expected_two_comp_conc == 0 or 
                               sample.expected_two_comp_conc is None):
            # The first expected_two_comp_conc is always 0
            # expected_two_comp_conc is None when init_study removes zeroes
            return False
        return True

    def _calculate_prediction_ratio(self, sample: Sample) -> float:
        """Calculate prediction error ratio for a sample.
        
        Args:
            sample: Sample to calculate ratio for
            
        Returns:
            Ratio between observed and predicted concentrations
        """
        delta = NUMERICAL_STABILITY_DELTA
        
        # Use best model prediction for ratio calculation
        if self.best_model == 'two_comp':
            predicted = sample.expected_two_comp_conc
        else:
            predicted = sample.expected_one_comp_conc
            
        if predicted is None:
            return 1.0
            
        return max(predicted / (sample.concentration + delta), 
                   sample.concentration / (predicted + delta))

    def _update_processing_status(self) -> None:
        """Update processing status based on analysis results and quality metrics."""
        if not self.with_outliers:
            self._set_status_without_outliers()
        else:
            self.processing_status = ProcessingStatus.PROCESSED_WITH_OUTLIER_REMOVED.value
            
        if self._check_unexpected_values():
            self.processing_status = ProcessingStatus.PROCESSED_POOR_DATA_QUALITY.value

    def _set_status_without_outliers(self) -> None:
        """Set processing status when no outliers were detected."""
        if not self.params_with_high_uncertainty:
            self.processing_status = ProcessingStatus.PROCESSED_SUCCESSFULLY.value  # no outlier and no uncertainty
        elif self.best_model == 'one_comp' or not self.is_iv:
            self.processing_status = ProcessingStatus.PROCESSED_HIGH_UNCERTAINTY.value  # no outlier, with uncertainty and best model is one_comp
        elif (len(self.params_with_high_uncertainty) == 1 and 
              self.params_with_high_uncertainty[0] == 'beta'):
            self.processing_status = ProcessingStatus.PROCESSED_2C_HIGH_UNCERTAINTY_CLEARANCE.value  # no outlier, best model is two_comp and with uncertainty in beta only
        elif (self.best_model == 'two_comp' and 
              len(self.params_with_high_uncertainty) == 2 and
              all(param in ['B', 'beta'] for param in self.params_with_high_uncertainty)):
            self.processing_status = ProcessingStatus.PROCESSED_2C_CLEARANCE_SUSPECTED.value  # no outlier, best model is two_comp and with uncertainty in beta or B
        else:
            self.processing_status = ProcessingStatus.PROCESSED_ROLLBACK_TO_1C.value  # no outlier, best model is two_comp and with uncertainty in a or alpha

    def _check_unexpected_values(self) -> bool:
        """Check for unexpected values in residuals.
        
        Returns:
            True if unexpected values (inf/nan) are found in residuals
        """
        comp_models = ['one_comp', 'two_comp'] if self.is_iv else ['two_comp']
        
        for comp in comp_models:
            residuals = [getattr(sample, f'{comp}_residual') for sample in self.samples]
            valid_residuals = [abs(x) for x in residuals if x is not None]
            
            if valid_residuals:
                avg_residual = np.mean(valid_residuals)
                if np.isinf(avg_residual) or np.isnan(avg_residual):
                    return True
                    
        return False


def validate_study_parameters(samples_df: pd.DataFrame, dose: float, parent_weight: float) -> None:
    """Validate input parameters for pharmacokinetic analysis.
    
    Args:
        samples_df: DataFrame containing sample data
        dose: Administered dose
        parent_weight: Molecular weight of parent compound
        
    Raises:
        ValueError: If any parameter is invalid
    """
    if not isinstance(samples_df, pd.DataFrame):
        raise ValueError('samples_df must be a pandas DataFrame')
        
    required_columns = ['sample_time', 'concentration']
    if not all(col in samples_df.columns for col in required_columns):
        raise ValueError(f'samples_df must have columns: {required_columns}')
        
    if not isinstance(dose, (int, float)) or dose <= 0:
        raise ValueError('dose must be a positive number')
        
    if not isinstance(parent_weight, (int, float)) or parent_weight <= 0:
        raise ValueError('parent_weight must be a positive number')


def get_samples_from_df(samples_df: pd.DataFrame) -> List[Sample]:
    """Convert DataFrame to list of Sample objects.
    
    Args:
        samples_df: DataFrame with sample_time and concentration columns
        
    Returns:
        List of Sample objects sorted by sample time
    """
    sorted_df = samples_df.sort_values(by='sample_time')
    samples = []
    
    for sample_order, (_, row) in enumerate(sorted_df.iterrows(), start=1):
        sample = Sample(
            sample_order=sample_order,
            sample_time=row['sample_time'],
            concentration=row['concentration']
        )
        samples.append(sample)
        
    return samples
