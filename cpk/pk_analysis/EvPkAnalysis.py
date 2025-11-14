from typing import Dict, List, Optional
from warnings import warn

import numpy as np
from scipy import integrate
from scipy.integrate import odeint
from scipy.optimize import least_squares, OptimizeResult

from ..pk_results.EvCpkResult import EvCpkResult
from .PkAnalysis import PkAnalysis

# Constants
SMALL_TIME_VALUE = 1e-12
SMALL_CONCENTRATION_VALUE = 1e-12
MINIMUM_TIME_THRESHOLD = 1e-5
HIGH_UNCERTAINTY_THRESHOLD = 0.4
DEFAULT_BIOAVAILABILITY = 0.3

# Weighting schemes for regression
WEIGHT_SCHEMES = ['1/Y', '1/Y2', '1/Y3']


class EvPkAnalysis(PkAnalysis):
    """Extravascular pharmacokinetic analysis for oral dosing.
    
    Implements compartmental analysis for extravascular (oral) dosing using 
    one-compartment and two-compartment pharmacokinetic models with absorption.
    """

    def __init__(self, dose: float) -> None:
        """Initialize EV pharmacokinetic analysis.
        
        Args:
            dose: Administered dose in mg/kg
        """
        super().__init__(dose)
        self.best_result_concs: Dict[str, np.array] = {}
        self.initial_params: Dict[str, List[float]] = {}
        self.fixed_np_times: Optional[np.array] = None
        self.fixed_np_concentrations: Optional[np.array] = None

    @property
    def is_iv(self) -> bool:
        """Return False for extravascular analysis."""
        return False

    def run_comp_regression(self) -> None:
        """Run compartmental regression for both one- and two-compartment models."""
        self._set_empirical_initial_params()
        self._fix_np_times_and_concentrations()
        self._run_ev_regression("one_comp")
        self._run_ev_regression("two_comp")

    def _run_ev_regression(self, model: str) -> None:
        """Run extravascular regression for specified model.
        
        Args:
            model: Model type ('one_comp' or 'two_comp')
        """
        results = {}
        
        # Test different weighting schemes
        for weight in WEIGHT_SCHEMES:
            try:
                results[weight] = self._get_extravascular_comp_result(weight, model)
            except (ValueError, RuntimeError, OverflowError) as e:
                warn(f"Regression failed for {model} with weight {weight}: {e}")
                continue
        
        if not results:
            warn(f"All regression attempts failed for {model}")
            return
            
        # Select best result based on weighted RMSE
        best_weight, best_result = min(results.items(), key=lambda x: x[1]['weighted_rmse'])
        
        self.best_result_concs[model] = best_result['predicted_concs']
        cpk_result = self._get_cpk_result(best_result, best_weight, model)
        self.results.append(cpk_result)

    def _fix_np_times_and_concentrations(self) -> None:
        """Fix time and concentration arrays for ODE integration.
        
        Adds small initial time point to improve ODE regression quality.
        This represents the implied data point (0, 0) in EV data.
        """
        self.fixed_np_times = self.np_times.copy()
        self.fixed_np_concentrations = self.np_concentrations.copy()
        
        # Add small initial time point if not already present
        if self.np_times[0] > MINIMUM_TIME_THRESHOLD:
            self.fixed_np_times = np.insert(self.np_times, 0, SMALL_TIME_VALUE)
            self.fixed_np_concentrations = np.insert(self.np_concentrations, 0, SMALL_CONCENTRATION_VALUE)

    def _get_extravascular_comp_result(self, weight: str, model: str) -> Dict:
        """Get regression result for extravascular compartmental model.
        
        Args:
            weight: Weighting scheme for regression
            model: Model type ('one_comp' or 'two_comp')
            
        Returns:
            Dictionary containing regression results
        """
        initial_params = self.initial_params[model]
        n_params = len(initial_params)
        
        # Set parameter bounds (all parameters must be positive)
        lower_bounds = [0] * n_params
        upper_bounds = [np.inf] * n_params
        
        # Perform least squares regression
        optimization_result = least_squares(
            self._residual_ev, 
            initial_params, 
            args=(weight, model), 
            bounds=(lower_bounds, upper_bounds)
        )
        
        # Calculate predicted concentrations
        predicted_concentrations = self._calculate_predicted_concentrations(optimization_result.x, model)
        
        # Calculate parameter variances
        param_variances = self._get_params_variance(predicted_concentrations, optimization_result, weight)
        
        return self._build_result_dict(
            optimization_result, predicted_concentrations, 
            param_variances, weight, model)

    def _calculate_predicted_concentrations(self, params: np.array, model: str) -> np.array:
        """Calculate predicted concentrations using ODE integration.

        Args:
            params: Optimized parameters
            model: Model type ('one_comp' or 'two_comp')
            
        Returns:
            Array of predicted concentrations
        """
        # Add zero time point for integration quality
        times_with_zero = np.insert(self.fixed_np_times, 0, 0)
        
        # Select appropriate ODE function
        if model == 'one_comp':
            ode_solution = self._odeint_extravascular_one_comp(params, times_with_zero)
        else:
            ode_solution = self._odeint_extravascular_two_comp(params, times_with_zero)
        
        # Extract concentrations (remove first zero point)
        predicted_c1 = ode_solution[1:, 0]
        
        # Ensure positive concentrations
        predicted_c1[predicted_c1 <= 0] = SMALL_CONCENTRATION_VALUE
        
        return predicted_c1

    def _build_result_dict(self, optimization_result: OptimizeResult, 
                          predicted_concs: np.array, param_variances: np.array,
                          weight: str, model: str) -> Dict:
        """Build result dictionary from optimization results.
        
        Args:
            optimization_result: Scipy optimization result
            predicted_concs: Predicted concentrations
            param_variances: Parameter variances
            weight: Weighting scheme used
            model: Model type
            
        Returns:
            Dictionary containing all results
        """
        params = optimization_result.x
        
        base_result = {
            'weight': weight,
            'weighted_rmse': self._get_weighted_rmse(predicted_concs),
            'cl': params[0],
            'v1': params[1],
            'aicc': self._get_aicc(predicted_concs, model),
            'cl_var': param_variances[0],
            'v1_var': param_variances[1],
            'predicted_concs': predicted_concs[1:]  # Remove initial zero time point
        }
        
        if model == 'two_comp':
            base_result.update({
                'v2': params[2],
                'cl2': params[3],
                'ka': params[4],
                'v2_var': param_variances[2],
                'cl2_var': param_variances[3],
                'ka_var': param_variances[4]
            })
        else:
            base_result.update({
                'v2': None,
                'cl2': None,
                'ka': params[2],
                'v2_var': None,
                'cl2_var': None,
                'ka_var': param_variances[2]
            })
            
        return base_result

    def _set_empirical_initial_params(self) -> None:
        """Set empirical initial parameter estimates based on data characteristics."""
        # Find maximum concentration and its time
        c_max_idx = np.argmax(self.np_concentrations)
        c_max_init = self.np_concentrations[c_max_idx]
        t_max_init = self.np_times[c_max_idx]
        
        # Estimate absorption rate constant
        ka_init = 3 / t_max_init if t_max_init > 0 else 1.0
        
        # Estimate volume of distribution
        v1_init = self.dose / c_max_init if c_max_init > 0 else 1.0
        
        # Estimate clearance from AUC
        auc_init = integrate.trapezoid(self.np_concentrations, x=self.np_times)
        cl_init = self.dose / auc_init if auc_init > 0 else 1.0
        
        # Two-compartment parameters
        q_init = 0.25 * cl_init
        v2_init = 0.5 * v1_init
        
        self.initial_params["one_comp"] = [cl_init, v1_init, ka_init]
        self.initial_params["two_comp"] = [cl_init, v1_init, v2_init, q_init, ka_init]

    def _residual_ev(self, params: np.array, weight: str, model: str) -> np.array:
        """Calculate residuals for extravascular model.
        
        Args:
            params: Parameter values
            weight: Weighting scheme
            model: Model type
            
        Returns:
            Array of weighted residuals
        """
        # Solve ODE system
        if model == 'one_comp':
            solution = self._odeint_extravascular_one_comp(params, self.fixed_np_times)
        else:
            solution = self._odeint_extravascular_two_comp(params, self.fixed_np_times)
        
        # Extract predicted concentrations
        c1_hat = np.array(solution[:, 0])
        c1_hat[c1_hat <= 0] = SMALL_CONCENTRATION_VALUE

        return self._apply_weight(c1_hat, weight)

    def _apply_weight(self, predicted_concs: np.array, weight: str) -> np.array:
        """Apply weighting scheme to residuals.
        
        Args:
            predicted_concs: Predicted concentrations
            weight: Weighting scheme
            
        Returns:
            Weighted residuals
        """
        observed = self.fixed_np_concentrations
        residuals = predicted_concs - observed
        
        # Observed-based weighting schemes
        if weight == '1/Y':
            return residuals / np.sqrt(observed)
        elif weight == '1/Y2':
            return residuals / observed
        elif weight == '1/Y3':
            return residuals / (observed ** 1.5)
            
        # Predicted-based weighting schemes
        elif weight == '1/Yhat':
            return residuals / np.sqrt(predicted_concs)
        elif weight == '1/Yhat2':
            return residuals / predicted_concs
        elif weight == '1/Yhat3':
            return residuals / (predicted_concs ** 1.5)
            
        # Log-based weighting schemes
        elif weight == 'log':
            return np.log(predicted_concs) - np.log(observed)
        elif weight == 'log10':
            return np.log10(predicted_concs) - np.log10(observed)
            
        # Combined log and observed weighting
        elif weight == 'log/Y':
            log_residuals = np.log(predicted_concs) - np.log(observed)
            return log_residuals / np.sqrt(observed)
        elif weight == 'log10/Y':
            log_residuals = np.log10(predicted_concs) - np.log10(observed)
            return log_residuals / np.sqrt(observed)
        elif weight == 'log/Y2':
            log_residuals = np.log(predicted_concs) - np.log(observed)
            return log_residuals / observed
        elif weight == 'log10/Y2':
            log_residuals = np.log10(predicted_concs) - np.log10(observed)
            return log_residuals / observed
            
        # Combined log and predicted weighting
        elif weight == 'log/Yhat':
            log_residuals = np.log(predicted_concs) - np.log(observed)
            return log_residuals / np.sqrt(predicted_concs)
        elif weight == 'log10/Yhat':
            log_residuals = np.log10(predicted_concs) - np.log10(observed)
            return log_residuals / np.sqrt(predicted_concs)
        elif weight == 'log/Yhat2':
            log_residuals = np.log(predicted_concs) - np.log(observed)
            return log_residuals / predicted_concs
            
        # Default fallback
        else:
            warn(f'{weight} not supported, using 1/Yhat by default')
            return residuals / np.sqrt(predicted_concs)

    def _get_aicc(self, predicted_concs: np.array, model: str) -> float:
        """Calculate corrected Akaike Information Criterion.
        
        Args:
            predicted_concs: Predicted concentrations
            model: Model type
            
        Returns:
            AICc value
        """
        residuals = predicted_concs - self.fixed_np_concentrations
        n, k = len(self.fixed_np_concentrations), len(self.initial_params[model])
        aic = n * np.log(np.sum(np.square(residuals)) / n) + 2 * k
        aicc = aic + (2 * k ** 2 + 2 * k) / (n - k - 1 + 1e-12)
        
        return aicc

    def _get_weighted_rmse(self, predicted_concs: np.array) -> float:
        """Calculate weighted root mean square error.
        
        Args:
            predicted_concs: Predicted concentrations
            
        Returns:
            Weighted RMSE value
        """
        # Calculate RMSE in linear scale
        linear_rmse = np.sqrt(np.mean(np.square(predicted_concs - self.fixed_np_concentrations)))
        
        # Calculate RMSE in log scale
        predicted_log = np.log10(predicted_concs)
        observed_log = np.log10(self.fixed_np_concentrations)
        log_rmse = np.sqrt(np.mean(np.square(predicted_log - observed_log)))
        
        # Combine linear and log RMSE with ratio weighting
        ratio = (np.sum(self.fixed_np_concentrations) / np.sum(np.abs(observed_log)))
        
        return linear_rmse + log_rmse * ratio

    def _odeint_extravascular_one_comp(self, params: np.array, times: np.array) -> np.array:
        """Solve one-compartment extravascular ODE system.
        
        Args:
            params: Parameters [CL, V1, Ka]
            times: Time points
            
        Returns:
            Solution array [concentration, amount_absorbed]
        """
        cl, v1, ka = params
        
        # Initial conditions: no drug in central compartment, full dose in absorption site
        initial_conditions = [0.0, self.dose]
        
        def ode_system(y, t, cl_param, v1_param, ka_param):
            """One-compartment EV ODE system.
            
            y[0]: Amount in central compartment (A1)
            y[1]: Amount at absorption site (Aa)
            """
            dydt = [
                ka_param * y[1] - (cl_param / v1_param) * y[0],  # Central compartment
                -ka_param * y[1]  # Absorption site
            ]
            return dydt
        
        solution = odeint(ode_system, initial_conditions, times, args=(cl, v1, ka), tcrit=times[:3])
        
        # Convert amounts to concentrations
        solution[:, 0] = np.asarray(solution)[:, 0] / v1
        
        return solution

    def _odeint_extravascular_two_comp(self, params: np.array, times: np.array) -> np.array:
        """Solve two-compartment extravascular ODE system.
        
        Args:
            params: Parameters [CL, V1, V2, CL2, Ka]
            times: Time points
            
        Returns:
            Solution array [c1, c2, amount_absorbed]
        """
        cl, v1, v2, cl2, ka = params
        
        # Initial conditions
        initial_conditions = [0.0, 0.0, self.dose]
        
        def ode_system(y, t, cl_param, v1_param, v2_param, cl2_param, ka_param):
            """Two-compartment EV ODE system.
            
            y[0]: Amount in central compartment (A1)
            y[1]: Amount in peripheral compartment (A2)
            y[2]: Amount at absorption site (Aa)
            """
            # Rate constants
            k12 = cl2_param / v1_param
            k21 = cl2_param / v2_param
            k10 = cl_param / v1_param
            
            dydt = [
                ka_param * y[2] - k10 * y[0] - k12 * y[0] + k21 * y[1],  # Central
                k12 * y[0] - k21 * y[1],  # Peripheral
                -ka_param * y[2]  # Absorption site
            ]
            return dydt
        
        solution = odeint(ode_system, initial_conditions, times, 
                         args=(cl, v1, v2, cl2, ka), tcrit=times[:3])
        
        # Convert amounts to concentrations
        solution = np.asarray(solution)
        solution[:, 0] = solution[:, 0] / v1
        solution[:, 1] = solution[:, 1] / v2
        
        return solution

    def _get_params_variance(self, predicted_concs: np.array, optimization_result: OptimizeResult, weight: str) -> np.array:
        """Calculate parameter variances from optimization result.
        
        Args:
            predicted_concs: Predicted concentrations
            optimization_result: Scipy optimization result
            weight: Weighting scheme used
            
        Returns:
            Array of parameter variances
        """
        n_params = len(optimization_result.x)
        
        try:
            covar = np.linalg.inv(np.dot(optimization_result.jac.T, optimization_result.jac)) * np.sum(
                np.square(self._apply_weight(predicted_concs, weight))) / (len(self.fixed_np_concentrations) - n_params)
        except (np.linalg.LinAlgError, ValueError):
            covar = np.zeros((n_params, n_params))
            
        params_var = np.sqrt(np.diag(covar))
        return params_var

    def calculate_expected_one_comp_conc(self, time: float) -> Optional[float]:
        """Calculate expected concentration for one-compartment model at given time.
        
        Args:
            time: Time point for prediction
            
        Returns:
            Expected concentration or None if calculation fails
        """
        return self._calculate_expected_conc(time, "one_comp")

    def calculate_expected_two_comp_conc(self, time: float) -> Optional[float]:
        """Calculate expected concentration for two-compartment model at given time.
        
        Args:
            time: Time point for prediction
            
        Returns:
            Expected concentration or None if calculation fails
        """
        return self._calculate_expected_conc(time, "two_comp")

    def _calculate_expected_conc(self, time: float, model: str) -> Optional[float]:
        """Calculate expected concentration for given model at specified time.
        
        Args:
            time: Time point for prediction
            model: Model type ('one_comp' or 'two_comp')
            
        Returns:
            Expected concentration or None if calculation fails
        """
        matching_indexes = np.where(self.np_times == time)[0]
        if len(matching_indexes) == 0:
            return None
        elif len(matching_indexes) > 1:
            raise ValueError("Repeated times in samples")
        
        time_idx = matching_indexes[0]
        return self.best_result_concs[model][time_idx]

    def calculate_params_with_high_uncertainty(self) -> None:
        """Identify parameters with high uncertainty (>200% relative standard error)."""
        best_model_result = self.get_result_by_model(model=self.best_model)
        
        # Define parameters to check based on model type
        if self.best_model == "two_comp":
            params_to_check = ['cl', 'v1', 'v2', 'cl2', 'ka']
        else:
            params_to_check = ['cl', 'v1', 'ka']
        
        # Check each parameter for high uncertainty
        for param in params_to_check:
            param_value = getattr(best_model_result, param)
            param_var_value = getattr(best_model_result, f"{param}_var")
            
            # Check if variance is NaN or relative error > 200%
            if np.isnan(param_var_value) or (param_var_value / param_value) > 2:
                self.params_with_high_uncertainty.append(param)

    def _get_cpk_result(self, result_dict: Dict, best_weight: str, model: str) -> EvCpkResult:
        """Create EvCpkResult from regression results.
        
        Args:
            result_dict: Dictionary of regression results
            best_weight: Best weighting scheme
            model: Model type
            
        Returns:
            EvCpkResult object
        """
        return EvCpkResult(
            model=model,
            best_weight=best_weight,
            best_result_stat=result_dict['weighted_rmse'],
            aicc=result_dict['aicc'],
            cl=result_dict['cl'] * 1e3 / 60 / self.parent_weight,  # L/min/kg
            v1=result_dict['v1'] * 1e3 / self.parent_weight,  # L/kg
            v2=result_dict['v2'] * 1e3 / self.parent_weight if model == "two_comp" else None,  # L/kg
            cl2=result_dict['cl2'] * 1e3 / 60 / self.parent_weight if model == "two_comp" else None,  # L/min/kg
            ka=result_dict['ka'],  # 1/hr
            cl_var=result_dict['cl_var'] * 1e3 / 60 / self.parent_weight,  # L/min/kg
            v1_var=result_dict['v1_var'] * 1e3 / self.parent_weight,  # L/kg
            v2_var=result_dict['v2_var'] * 1e3 / self.parent_weight if model == "two_comp" else None,  # L/kg
            cl2_var=result_dict['cl2_var'] * 1e3 / 60 / self.parent_weight if model == "two_comp" else None,  # L/min/kg
            ka_var=result_dict['ka_var']
        )
