import warnings
from typing import Optional, Tuple

import numpy as np
from lmfit import Minimizer, Parameters

from .PkAnalysis import PkAnalysis
from ..pk_results.IvCpkResult import IvCpkResult

# Constants
DEFAULT_DETECTION_LIMIT = 1e-25
RESIDUAL_TOLERANCE = 0.0005
HIGH_UNCERTAINTY_THRESHOLD = 0.4

# Pharmacokinetically meaningful fallback values (from original implementation)
DEFAULT_INITIAL_A = 0.1
DEFAULT_INITIAL_B = 0.01
DEFAULT_INITIAL_ALPHA_ONE_COMP = 0.1
DEFAULT_INITIAL_ALPHA_TWO_COMP = 2.0
DEFAULT_INITIAL_BETA = 0.1


class IvPkAnalysis(PkAnalysis):
    """Intravenous pharmacokinetic analysis for compartmental modeling.
    
    Implements compartmental analysis for intravenous dosing using 
    one-compartment and two-compartment pharmacokinetic models.
    """

    def __init__(self, dose: float) -> None:
        """Initialize IV pharmacokinetic analysis.
        
        Args:
            dose: Administered dose in mg/kg
        """
        super().__init__(dose)

    @property
    def is_iv(self) -> bool:
        """Return True for intravenous analysis."""
        return True

    def run_comp_regression(self) -> None:
        """Run compartmental regression for both one- and two-compartment models."""
        self._check_parent_weight()
        self._calculate_one_comp_parameters()
        self._calculate_two_comp_parameters()
        self._verify_and_exchange_alpha_beta_values()

    def _check_parent_weight(self) -> None:
        """Validate parent weight and set to None if invalid."""
        if (self.parent_weight is None or
                self.parent_weight <= 0 or
                np.isnan(self.parent_weight)):
            self.parent_weight = None
            warnings.warn("Invalid or missing parent weight, setting to None", UserWarning)

    def _calculate_one_comp_parameters(self) -> None:
        """Calculate parameters for one-compartment model."""
        initial_A, initial_alpha = self._one_comp_initial_guess()

        params = Parameters()
        params.add('A', value=initial_A, min=0)
        params.add('alpha', value=initial_alpha, min=0)

        minimizer = Minimizer(self._one_comp_regression, params)
        result = minimizer.minimize(method='least_square')

        # Extract results
        fitted_params = self._extract_one_comp_results(result)
        t_max = max(self.times)

        cpk_result = IvCpkResult(
            model="one_comp",
            A=fitted_params['A'],
            B=None,
            alpha=fitted_params['alpha'],
            beta=None,
            aic=result.aic,
            bic=result.bic,
            stderr_A=fitted_params['stderr_A'],
            stderr_B=None,
            stderr_alpha=fitted_params['stderr_alpha'],
            stderr_beta=None,
            study_parent_weight=self.parent_weight,
            study_dose=self.dose,
            len_samples=len(self.concentrations) if self.concentrations else 0,
            t_max=t_max,
            params_covariance=result.covar,
            param_names=result.var_names
        )

        self.results.append(cpk_result)

    def _calculate_two_comp_parameters(self) -> None:
        """Calculate parameters for two-compartment model."""
        initial_params = self._two_comp_initial_guess()

        params = Parameters()
        params.add('A', value=initial_params[0], min=0)
        params.add('alpha', value=initial_params[2], min=0)
        params.add('B', value=initial_params[1], min=0)
        params.add('beta', value=initial_params[3], min=0)

        minimizer = Minimizer(self._two_comp_regression, params)
        result = minimizer.minimize(method='least_square')

        # Extract results
        fitted_params = self._extract_two_comp_results(result)
        t_max = max(self.times) if self.times else 0

        cpk_result = IvCpkResult(
            model="two_comp",
            A=fitted_params['A'],
            B=fitted_params['B'],
            alpha=fitted_params['alpha'],
            beta=fitted_params['beta'],
            aic=result.aic,
            bic=result.bic,
            stderr_A=fitted_params['stderr_A'],
            stderr_B=fitted_params['stderr_B'],
            stderr_alpha=fitted_params['stderr_alpha'],
            stderr_beta=fitted_params['stderr_beta'],
            study_parent_weight=self.parent_weight,
            study_dose=self.dose,
            len_samples=len(self.concentrations) if self.concentrations else 0,
            t_max=t_max,
            params_covariance=result.covar,
            param_names=result.var_names
        )

        self.results.append(cpk_result)

    def _one_comp_initial_guess(self) -> Tuple[float, float]:
        """Generate initial parameter guess for one-compartment model.
        
        Returns:
            Tuple of (A, alpha) initial values
        """
        # A parameter is maximum concentration value
        initial_A = max(self.concentrations)
        
        # Calculate elimination rate constant from slopes
        slopes = []
        for i in range(1, len(self.times)):
            try:
                log_slope = -(np.log(self.concentrations[i]) - np.log(self.concentrations[i - 1])) / (
                        self.times[i] - self.times[i - 1])
                slopes.append(abs(log_slope))
            except (ZeroDivisionError, ValueError, OverflowError):
                continue
        
        initial_alpha = abs(sum(slopes) / len(slopes)) if slopes else DEFAULT_INITIAL_ALPHA_ONE_COMP
        
        if np.isnan(initial_alpha) or initial_alpha <= 0:
            initial_alpha = DEFAULT_INITIAL_ALPHA_ONE_COMP
            
        if np.isnan(initial_A) or initial_A <= 0:
            initial_A = DEFAULT_INITIAL_A
            
        return initial_A, initial_alpha

    def _two_comp_initial_guess(self) -> Tuple[float, float, float, float]:
        """Generate initial parameter guess for two-compartment model.
        
        Returns:
            Tuple of (A, B, alpha, beta) initial values
        """
        try:
            # Calculate slopes from point to point
            slopes = []
            for i in range(len(self.times) - 1):
                time_diff = self.times[i + 1] - self.times[i]
                if time_diff > 0:
                    conc_diff = self.concentrations[i + 1] - self.concentrations[i]
                    slope = abs(conc_diff / time_diff)
                    slopes.append(slope)

            # Calculate changes in slope
            delta_slopes = []
            for i in range(len(slopes) - 1):
                delta_slope = slopes[i + 1] - slopes[i]
                delta_slopes.append(delta_slope)

            # Find index of end of elimination
            cut_off_idx = np.argmax(np.array(delta_slopes)) if delta_slopes else 0
            t_cut_off = int(min(cut_off_idx + 2, len(self.times) - 1))

            idx_cmax = np.argmax(self.concentrations)
            cmax = np.max(self.concentrations)

            # Calculate alpha and beta (matching old implementation)
            time_span = self.times[-1] - self.times[idx_cmax]
            if time_span > 0:
                alpha = beta = abs(-(np.log(self.concentrations[-1]) - np.log(cmax)) / time_span)
            else:
                alpha = DEFAULT_INITIAL_ALPHA_TWO_COMP
                beta = DEFAULT_INITIAL_BETA

            # Calculate A and B parameters using exponential decay model
            initial_A = cmax / np.exp(-alpha * self.times[idx_cmax])
            initial_B = self.concentrations[t_cut_off] / np.exp(-beta * self.times[t_cut_off])

            # Apply fallback values with same logic as old implementation
            if np.isnan(initial_A) or initial_A <= 0:
                initial_A = DEFAULT_INITIAL_A
            if np.isnan(initial_B) or initial_B <= 0:
                initial_B = DEFAULT_INITIAL_B
            if np.isnan(alpha) or alpha <= 0:
                alpha = DEFAULT_INITIAL_ALPHA_TWO_COMP
            if np.isnan(beta) or beta <= 0:
                beta = DEFAULT_INITIAL_BETA

            return initial_A, initial_B, alpha, beta

        except (IndexError, ValueError, ZeroDivisionError):
            return DEFAULT_INITIAL_A, DEFAULT_INITIAL_B, DEFAULT_INITIAL_ALPHA_TWO_COMP, DEFAULT_INITIAL_BETA

    def _one_comp_regression(self, params: Parameters) -> np.ndarray:
        """Regression function for one-compartment model.
        
        Args:
            params: Parameter object containing A and alpha
            
        Returns:
            Array of residuals
        """
        A_param = params['A']
        alpha_param = params['alpha']

        times_array = np.array(self.times)
        model_conc = A_param * np.exp(-alpha_param * times_array)

        concentrations_array = np.array(self.concentrations)

        # Apply detection limit
        model_conc = np.maximum(model_conc, DEFAULT_DETECTION_LIMIT)
        concentrations_array = np.maximum(concentrations_array, DEFAULT_DETECTION_LIMIT)

        # Calculate log residuals
        residuals = np.log(model_conc) - np.log(concentrations_array)

        return self._clean_residuals(residuals)

    def _two_comp_regression(self, params: Parameters) -> np.ndarray:
        """Regression function for two-compartment model.
        
        Args:
            params: Parameter object containing A, B, alpha, beta
            
        Returns:
            Array of residuals
        """
        A_param = params['A']
        B_param = params['B']
        alpha_param = params['alpha']
        beta_param = params['beta']

        times_array = np.array(self.times)
        model_conc = (A_param * np.exp(-alpha_param * times_array) +
                      B_param * np.exp(-beta_param * times_array))

        concentrations_array = np.array(self.concentrations)

        # Apply detection limit
        model_conc = np.maximum(model_conc, DEFAULT_DETECTION_LIMIT)
        concentrations_array = np.maximum(concentrations_array, DEFAULT_DETECTION_LIMIT)

        # Calculate log residuals
        residuals = np.log(model_conc) - np.log(concentrations_array)

        return self._clean_residuals(residuals)

    def _clean_residuals(self, residuals: np.ndarray) -> np.ndarray:
        """Clean residuals by removing invalid values.
        
        Args:
            residuals: Array of residuals to clean
            
        Returns:
            Cleaned residuals array
        """
        cleaned = residuals.copy()

        for i in range(len(cleaned)):
            if (np.abs(cleaned[i]) < RESIDUAL_TOLERANCE or
                    np.isinf(cleaned[i]) or
                    np.isnan(cleaned[i])):
                cleaned[i] = 0

        return cleaned

    def _extract_one_comp_results(self, result) -> dict:
        """Extract results from one-compartment fitting.
        
        Args:
            result: Minimizer result object
            
        Returns:
            Dictionary of extracted parameters
        """
        return {
            'A': result.params["A"].value,
            'alpha': result.params["alpha"].value,
            'stderr_A': (result.params["A"].stderr
                         if result.params["A"].stderr is not None else np.nan),
            'stderr_alpha': (result.params["alpha"].stderr
                             if result.params["alpha"].stderr is not None else np.nan)
        }

    def _extract_two_comp_results(self, result) -> dict:
        """Extract results from two-compartment fitting.
        
        Args:
            result: Minimizer result object
            
        Returns:
            Dictionary of extracted parameters
        """
        return {
            'A': result.params["A"].value,
            'B': result.params["B"].value,
            'alpha': result.params["alpha"].value,
            'beta': result.params["beta"].value,
            'stderr_A': (result.params["A"].stderr
                         if result.params["A"].stderr is not None else np.nan),
            'stderr_B': (result.params["B"].stderr
                         if result.params["B"].stderr is not None else np.nan),
            'stderr_alpha': (result.params["alpha"].stderr
                             if result.params["alpha"].stderr is not None else np.nan),
            'stderr_beta': (result.params["beta"].stderr
                            if result.params["beta"].stderr is not None else np.nan)
        }

    def calculate_expected_one_comp_conc(self, time: float) -> Optional[float]:
        """Calculate expected concentration for one-compartment model.
        
        Args:
            time: Time point for prediction
            
        Returns:
            Expected concentration at given time
        """
        try:
            result = self.get_result_by_model(model="one_comp")
            return result.A * np.exp(-result.alpha * time)
        except (StopIteration, AttributeError):
            return None

    def calculate_expected_two_comp_conc(self, time: float) -> Optional[float]:
        """Calculate expected concentration for two-compartment model.
        
        Args:
            time: Time point for prediction
            
        Returns:
            Expected concentration at given time
        """
        try:
            result = self.get_result_by_model(model="two_comp")
            return (result.A * np.exp(-result.alpha * time) +
                    result.B * np.exp(-result.beta * time))
        except (StopIteration, AttributeError):
            return None

    def _verify_and_exchange_alpha_beta_values(self) -> None:
        """Ensure alpha > beta for two-compartment model by swapping if necessary."""
        try:
            two_comp_result = self.get_result_by_model(model="two_comp")

            if two_comp_result.alpha <= two_comp_result.beta:
                # Swap alpha/beta and A/B parameters
                (two_comp_result.A, two_comp_result.B) = (two_comp_result.B, two_comp_result.A)
                (two_comp_result.stderr_A, two_comp_result.stderr_B) = (
                    two_comp_result.stderr_B, two_comp_result.stderr_A)
                (two_comp_result.alpha, two_comp_result.beta) = (
                    two_comp_result.beta, two_comp_result.alpha)
                (two_comp_result.stderr_alpha, two_comp_result.stderr_beta) = (
                    two_comp_result.stderr_beta, two_comp_result.stderr_alpha)

        except StopIteration:
            # Two-compartment result not available
            pass

    def calculate_params_with_high_uncertainty(self) -> None:
        """Identify parameters with high uncertainty (>40% relative standard error)."""
        try:
            best_model_result = self.get_result_by_model(model=self.best_model)

            # Check parameter uncertainties
            self._check_parameter_uncertainty(best_model_result, 'A', 'stderr_A')
            self._check_parameter_uncertainty(best_model_result, 'alpha', 'stderr_alpha')

            # Check B and beta for two-compartment model
            if best_model_result.B is not None:
                self._check_parameter_uncertainty(best_model_result, 'B', 'stderr_B')
            if best_model_result.beta is not None:
                self._check_parameter_uncertainty(best_model_result, 'beta', 'stderr_beta')

        except (StopIteration, AttributeError):
            # Best model result not available
            pass

    def _check_parameter_uncertainty(self, result, param_name: str, stderr_name: str) -> None:
        """Check if parameter has high uncertainty and add to uncertainty list.
        
        Args:
            result: Regression result object
            param_name: Name of parameter to check
            stderr_name: Name of standard error attribute
        """
        param_value = getattr(result, param_name)
        stderr_value = getattr(result, stderr_name)

        if param_value is not None and param_value != 0:
            if (np.isnan(stderr_value) or
                    (stderr_value / abs(param_value)) > HIGH_UNCERTAINTY_THRESHOLD):
                self.params_with_high_uncertainty.append(param_name)
