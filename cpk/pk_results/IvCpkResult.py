from typing import List, Optional

import numpy as np
import pandas as pd

from .CpkResultCovariance import CpkResultCovariance

# Constants
MOLECULAR_WEIGHT_CONVERSION = 1000  # Convert mg/kg to proper units
MINUTES_TO_HOURS = 60


class IvCpkResult:
    """Results from intravenous compartmental pharmacokinetic analysis.
    
    Contains fitted parameters and derived pharmacokinetic parameters for 
    one-compartment and two-compartment models from intravenous dosing data.
    """

    def __init__(self,
                 model: str,
                 A: Optional[float],
                 B: Optional[float],
                 alpha: Optional[float],
                 beta: Optional[float],
                 aic: Optional[float],
                 bic: Optional[float],
                 stderr_A: Optional[float],
                 stderr_B: Optional[float],
                 stderr_alpha: Optional[float],
                 stderr_beta: Optional[float],
                 study_parent_weight: Optional[float],
                 study_dose: float,
                 len_samples: int,
                 t_max: float,
                 params_covariance: Optional[np.ndarray],
                 param_names: Optional[List[str]]) -> None:
        """Initialize IV compartmental analysis result.
        
        Args:
            model: Compartmental model type ('one_comp' or 'two_comp')
            A: Distribution phase amplitude coefficient
            B: Elimination phase amplitude coefficient (two-comp only)
            alpha: Distribution phase rate constant (1/h)
            beta: Elimination phase rate constant (1/h, two-comp only)
            aic: Akaike Information Criterion
            bic: Bayesian Information Criterion
            stderr_A: Standard error of A parameter
            stderr_B: Standard error of B parameter
            stderr_alpha: Standard error of alpha parameter
            stderr_beta: Standard error of beta parameter
            study_parent_weight: Molecular weight of parent compound (g/mol)
            study_dose: Administered dose (mg/kg)
            len_samples: Number of samples in the study
            t_max: Maximum time point in study (h)
            params_covariance: Parameter covariance matrix
            param_names: Names of fitted parameters
        """
        # Store input parameters
        self.model: str = model
        self.A: Optional[float] = A
        self.B: Optional[float] = B
        self.alpha: Optional[float] = alpha
        self.beta: Optional[float] = beta
        self.aic: Optional[float] = aic
        self.bic: Optional[float] = bic
        self.stderr_A: Optional[float] = stderr_A
        self.stderr_B: Optional[float] = stderr_B
        self.stderr_alpha: Optional[float] = stderr_alpha
        self.stderr_beta: Optional[float] = stderr_beta
        self.study_parent_weight: Optional[float] = study_parent_weight
        self.study_dose: float = study_dose
        self.len_samples: int = len_samples

        # Calculate derived pharmacokinetic parameters
        self.k10: Optional[float] = self._calculate_k10()
        self.k12: Optional[float] = self._calculate_k12()
        self.k21: Optional[float] = self._calculate_k21()
        self.V1: Optional[float] = self._calculate_V1()  # L/kg
        self.V2: Optional[float] = self._calculate_V2()  # L/kg
        self.cl: Optional[float] = self._calculate_cl()  # L/min/kg
        self.Q: Optional[float] = self._calculate_Q()  # L/min/kg
        self.aicc: Optional[float] = self._calculate_aicc()
        self.auc_t: Optional[float] = self._calculate_auc_t(t_max)
        self.auc_inf: Optional[float] = self._calculate_auc_inf()
        self.mrt: Optional[float] = self._calculate_mrt()
        self.effective_half_life: Optional[float] = self._calculate_effective_half_life()
        self.terminal_half_life: Optional[float] = self._calculate_terminal_half_life()

        # Calculate parameter covariances
        covariance_params = (params_covariance, param_names)
        self.covariances: List[CpkResultCovariance] = self._calculate_covariance_results(*covariance_params)

    def _calculate_k10(self) -> Optional[float]:
        """Calculate elimination rate constant from central compartment (1/h).
        
        Returns:
            Elimination rate constant or None if calculation not possible
        """
        if self.alpha is None:
            return None

        if self.model == "one_comp":
            return self.alpha

        if None in [self.A, self.B, self.beta]:
            return None

        numerator = (self.alpha * self.beta) * (self.A + self.B)
        denominator = (self.A * self.beta) + (self.B * self.alpha)

        return numerator / denominator if denominator != 0 else None

    def _calculate_k12(self) -> Optional[float]:
        """Calculate inter-compartmental rate constant (1/h).
        
        Returns:
            Inter-compartmental rate constant or None for one-comp model
        """
        if self.model == "one_comp":
            return None

        if None in [self.A, self.B, self.alpha, self.beta]:
            return None

        numerator = self.A * self.B * ((self.beta - self.alpha) ** 2)
        denominator = (self.A + self.B) * ((self.A * self.beta) + (self.B * self.alpha))

        return numerator / denominator if denominator != 0 else None

    def _calculate_k21(self) -> Optional[float]:
        """Calculate return rate constant from peripheral compartment (1/h).
        
        Returns:
            Return rate constant or None for one-comp model
        """
        if self.model == "one_comp":
            return None

        if None in [self.A, self.B, self.alpha, self.beta]:
            return None

        numerator = (self.A * self.beta) + (self.B * self.alpha)
        denominator = self.A + self.B

        return numerator / denominator if denominator != 0 else None

    def _calculate_V1(self) -> Optional[float]:
        """Calculate central volume of distribution (L/kg).
        
        Returns:
            Central volume of distribution or None if calculation not possible
        """
        if self.study_parent_weight is None or self.A is None:
            return None

        if self.model == "one_comp":
            divisor = self.A
        else:
            if self.B is None:
                return None
            divisor = self.A + self.B

        if divisor == 0:
            return None

        return (self.study_dose / divisor *
                MOLECULAR_WEIGHT_CONVERSION / self.study_parent_weight)

    def _calculate_V2(self) -> Optional[float]:
        """Calculate peripheral volume of distribution (L/kg).
        
        Returns:
            Peripheral volume of distribution or None for one-comp model
        """
        if (self.model == "one_comp" or
                None in [self.V1, self.k12, self.k21] or
                self.k21 == 0):
            return None

        return self.V1 * (self.k12 / self.k21)

    def _calculate_cl(self) -> Optional[float]:
        """Calculate clearance (L/min/kg).
        
        Returns:
            Clearance or None if calculation not possible
        """
        if None in [self.V1, self.k10]:
            return None

        return self.k10 * self.V1 / MINUTES_TO_HOURS

    def _calculate_Q(self) -> Optional[float]:
        """Calculate inter-compartmental clearance (L/min/kg).
        
        Returns:
            Inter-compartmental clearance or None for one-comp model
        """
        if (self.model == "one_comp" or
                None in [self.V1, self.k12]):
            return None

        return self.k12 * self.V1 / MINUTES_TO_HOURS

    def _calculate_aicc(self) -> Optional[float]:
        """Calculate corrected Akaike Information Criterion.
        
        Returns:
            AICc value or None if AIC not available
        """
        if self.aic is None:
            return None

        num_params = 2 if self.model == "one_comp" else 4
        sample_size = self.len_samples

        correction = (2 * num_params ** 2 + 2 * num_params) / (sample_size - num_params - 1 + 1e-12)

        return self.aic + correction

    def _calculate_auc_t(self, t_max: float) -> Optional[float]:
        """Calculate area under curve up to time t.
        
        Args:
            t_max: Maximum time point
            
        Returns:
            AUC from 0 to t_max or None if calculation not possible
        """
        if self.alpha is None:
            return None

        if self.model == "one_comp":
            if self.A is None:
                return None
            return (self.A / self.alpha) * (1 - np.exp(-self.alpha * t_max))

        if None in [self.A, self.B, self.beta]:
            return None

        term1 = (self.A / self.alpha) * (1 - np.exp(-self.alpha * t_max))
        term2 = (self.B / self.beta) * (1 - np.exp(-self.beta * t_max))

        return term1 + term2

    def _calculate_auc_inf(self) -> Optional[float]:
        """Calculate area under curve from 0 to infinity.
        
        Returns:
            AUC from 0 to infinity or None if calculation not possible
        """
        if self.alpha is None:
            return None

        if self.model == "one_comp":
            if self.A is None:
                return None
            return self.A / self.alpha

        if None in [self.A, self.B, self.beta]:
            return None

        return self.A / self.alpha + self.B / self.beta

    def _calculate_mrt(self) -> Optional[float]:
        """Calculate mean residence time.
        
        Returns:
            Mean residence time or None if calculation not possible
        """
        if self.alpha is None:
            return None

        if self.model == "one_comp":
            return 1 / self.alpha

        if None in [self.beta, self.k21]:
            return None

        return (1 / self.alpha) + (1 / self.beta) - (1 / self.k21)

    def _calculate_effective_half_life(self) -> Optional[float]:
        """Calculate effective half-life.
        
        Returns:
            Effective half-life or None if MRT not available
        """
        if self.mrt is None:
            return None

        return np.log(2) * self.mrt

    def _calculate_terminal_half_life(self) -> Optional[float]:
        """Calculate terminal half-life.
        
        Returns:
            Terminal half-life or None if calculation not possible
        """
        if self.model == "one_comp":
            if self.alpha is None:
                return None
            return np.log(2) / self.alpha

        if self.beta is None:
            return None

        return np.log(2) / self.beta

    def _calculate_covariance_results(self,
                                      params_covariance: Optional[np.ndarray],
                                      param_names: Optional[List[str]]) -> List[CpkResultCovariance]:
        """Calculate parameter covariances using Monte Carlo simulation.
        
        Uses multivariate normal sampling to propagate parameter uncertainty
        through derived pharmacokinetic parameters.
        
        Args:
            params_covariance: Parameter covariance matrix
            param_names: Names of parameters
            
        Returns:
            List of covariance results between derived parameters
        """
        if params_covariance is None or param_names is None:
            return []

        try:
            if self.model == "one_comp":
                covariance_matrix = self._calculate_covariance_matrix_one_comp(
                    params_covariance, param_names)
            else:
                covariance_matrix = self._calculate_covariance_matrix_two_comp(
                    params_covariance, param_names)

            return self._get_regression_result_covariances_from_df(covariance_matrix)

        except (ValueError, np.linalg.LinAlgError, AttributeError):
            return []

    def _calculate_covariance_matrix_one_comp(self,
                                              params_covariance: np.ndarray,
                                              param_names: List[str]) -> pd.DataFrame:
        """Calculate covariance matrix for one-compartment model using Monte Carlo simulation.
        
        Generates random samples from parameter distributions and calculates
        covariances between derived pharmacokinetic parameters.
        
        Args:
            params_covariance: Parameter covariance matrix
            param_names: Parameter names
            
        Returns:
            DataFrame with parameter covariances
        """
        if params_covariance is None:
            return pd.DataFrame()
            
        try:
            # Generate random samples from parameter distribution
            params_array = np.array([self._get_param_by_name(name) for name in param_names])
            random_samples = np.random.default_rng().multivariate_normal(
                mean=params_array, cov=params_covariance, size=10000)
            
            # Filter valid samples (all positive)
            valid_samples = random_samples[np.all(random_samples >= 0, axis=1)]
            
            if len(valid_samples) == 0:
                return pd.DataFrame()

            # Extract parameter samples
            A_samples = valid_samples[:, param_names.index('A')]
            alpha_samples = valid_samples[:, param_names.index('alpha')]
            
            # Calculate derived parameters using vectorized methods
            V1_samples = self._calculate_V1_vectorized(A=A_samples)
            k10_samples = self._calculate_k10_vectorized(alpha=alpha_samples)
            cl_samples = self._calculate_cl_vectorized(V1=V1_samples, k10=k10_samples)

            if V1_samples is None or cl_samples is None:
                return pd.DataFrame()
                
            # Build covariance matrix from parameter samples
            X = np.stack((V1_samples, cl_samples), axis=1)
            covariance_matrix = np.cov(X, rowvar=False)
            
            return pd.DataFrame(covariance_matrix, columns=["V1", "cl"], index=["V1", "cl"])

        except (ValueError, np.linalg.LinAlgError, AttributeError):
            return pd.DataFrame()

    def _calculate_covariance_matrix_two_comp(self,
                                              params_covariance: np.ndarray,
                                              param_names: List[str]) -> pd.DataFrame:
        """Calculate covariance matrix for two-compartment model using Monte Carlo simulation.
        
        Generates random samples from parameter distributions and calculates
        covariances between derived pharmacokinetic parameters.
        
        Args:
            params_covariance: Parameter covariance matrix
            param_names: Parameter names
            
        Returns:
            DataFrame with parameter covariances
        """
        if params_covariance is None:
            return pd.DataFrame()
            
        try:
            # Generate random samples from parameter distribution
            params_array = np.array([self._get_param_by_name(name) for name in param_names])
            random_samples = np.random.default_rng().multivariate_normal(
                mean=params_array, cov=params_covariance, size=10000)
            
            # Filter valid samples (all positive)
            valid_samples = random_samples[np.all(random_samples >= 0, axis=1)]
            
            if len(valid_samples) == 0:
                return pd.DataFrame()

            # Extract parameter samples
            A_samples = valid_samples[:, param_names.index('A')]
            alpha_samples = valid_samples[:, param_names.index('alpha')]
            B_samples = valid_samples[:, param_names.index('B')]
            beta_samples = valid_samples[:, param_names.index('beta')]

            # Calculate derived parameters using vectorized methods
            k10_samples = self._calculate_k10_vectorized(A=A_samples, alpha=alpha_samples, B=B_samples, beta=beta_samples)
            k12_samples = self._calculate_k12_vectorized(A=A_samples, alpha=alpha_samples, B=B_samples, beta=beta_samples)
            k21_samples = self._calculate_k21_vectorized(A=A_samples, alpha=alpha_samples, B=B_samples, beta=beta_samples)

            V1_samples = self._calculate_V1_vectorized(A=A_samples, B=B_samples)
            V2_samples = self._calculate_V2_vectorized(V1=V1_samples, k12=k12_samples, k21=k21_samples)
            cl_samples = self._calculate_cl_vectorized(V1=V1_samples, k10=k10_samples)
            Q_samples = self._calculate_Q_vectorized(V1=V1_samples, k12=k12_samples)

            if any(x is None for x in [V1_samples, cl_samples, V2_samples, Q_samples]):
                return pd.DataFrame()
                
            # Build covariance matrix from parameter samples
            X = np.stack((V1_samples, cl_samples, V2_samples, Q_samples), axis=1)
            covariance_matrix = np.cov(X, rowvar=False)
            
            return pd.DataFrame(covariance_matrix, columns=["V1", "cl", "V2", "Q"], index=["V1", "cl", "V2", "Q"])

        except (ValueError, np.linalg.LinAlgError, AttributeError):
            return pd.DataFrame()

    # Internal calculation methods for covariance analysis (work with both scalar and array inputs)
    def _calculate_k10_vectorized(self, alpha, A=None, B=None, beta=None):
        """Calculate elimination rate constant from central compartment.
        
        Supports both scalar and array inputs for Monte Carlo simulation.
        
        Args:
            alpha: Distribution phase rate constant(s)
            A: Distribution phase amplitude coefficient(s) (for two-comp model)
            B: Elimination phase amplitude coefficient(s) (for two-comp model)
            beta: Elimination phase rate constant(s) (for two-comp model)
            
        Returns:
            Elimination rate constant(s) from central compartment (1/h)
        """
        if self.model == "one_comp":
            return alpha
        return ((alpha * beta) * (A + B)) / ((A * beta) + (B * alpha))

    def _calculate_k12_vectorized(self, alpha, A, B, beta):
        """Calculate inter-compartmental rate constant.
        
        Supports both scalar and array inputs for Monte Carlo simulation.
        
        Args:
            alpha: Distribution phase rate constant(s)
            A: Distribution phase amplitude coefficient(s)
            B: Elimination phase amplitude coefficient(s)
            beta: Elimination phase rate constant(s)
            
        Returns:
            Inter-compartmental rate constant(s) (1/h) or None for one-comp model
        """
        if self.model == "one_comp":
            return None
        return (A * B * ((beta - alpha) ** 2)) / ((A + B) * ((A * beta) + (B * alpha)))

    def _calculate_k21_vectorized(self, alpha, A, B, beta):
        """Calculate return rate constant from peripheral compartment.
        
        Supports both scalar and array inputs for Monte Carlo simulation.
        
        Args:
            alpha: Distribution phase rate constant(s)
            A: Distribution phase amplitude coefficient(s)
            B: Elimination phase amplitude coefficient(s)
            beta: Elimination phase rate constant(s)
            
        Returns:
            Return rate constant(s) from peripheral compartment (1/h) or None for one-comp model
        """
        if self.model == "one_comp":
            return None
        return ((A * beta) + (B * alpha)) / (A + B)

    def _calculate_V1_vectorized(self, A, B=None):
        """Calculate central volume of distribution.
        
        Supports both scalar and array inputs for Monte Carlo simulation.
        
        Args:
            A: Distribution phase amplitude coefficient(s)
            B: Elimination phase amplitude coefficient(s) (for two-comp model)
            
        Returns:
            Central volume(s) of distribution (L/kg) or None if calculation not possible
        """
        if self.study_parent_weight is None:
            return None
        if self.model == "one_comp":
            return self.study_dose / A * MOLECULAR_WEIGHT_CONVERSION / self.study_parent_weight
        return self.study_dose / (A + B) * MOLECULAR_WEIGHT_CONVERSION / self.study_parent_weight

    def _calculate_V2_vectorized(self, V1, k12, k21):
        """Calculate peripheral volume of distribution.
        
        Supports both scalar and array inputs for Monte Carlo simulation.
        
        Args:
            V1: Central volume(s) of distribution
            k12: Inter-compartmental rate constant(s)
            k21: Return rate constant(s) from peripheral compartment
            
        Returns:
            Peripheral volume(s) of distribution (L/kg) or None for one-comp model
        """
        if V1 is None or self.model == "one_comp":
            return None
        return V1 * (k12 / k21)

    def _calculate_cl_vectorized(self, V1, k10):
        """Calculate clearance.
        
        Supports both scalar and array inputs for Monte Carlo simulation.
        
        Args:
            V1: Central volume(s) of distribution
            k10: Elimination rate constant(s) from central compartment
            
        Returns:
            Clearance(s) (L/min/kg) or None if calculation not possible
        """
        if self.study_parent_weight is None:
            return None
        return k10 * V1 / MINUTES_TO_HOURS

    def _calculate_Q_vectorized(self, V1, k12):
        """Calculate inter-compartmental clearance.
        
        Supports both scalar and array inputs for Monte Carlo simulation.
        
        Args:
            V1: Central volume(s) of distribution
            k12: Inter-compartmental rate constant(s)
            
        Returns:
            Inter-compartmental clearance(s) (L/min/kg) or None for one-comp model
        """
        if V1 is None or self.model == "one_comp":
            return None
        return k12 * V1 / MINUTES_TO_HOURS

    def _get_regression_result_covariances_from_df(self,
                                                   covariance_matrix: pd.DataFrame) -> List[CpkResultCovariance]:
        """Extract covariance results from DataFrame.
        
        Args:
            covariance_matrix: Covariance matrix DataFrame
            
        Returns:
            List of CpkResultCovariance objects
        """
        if covariance_matrix.empty:
            return []

        covariances = []

        for i, var1 in enumerate(covariance_matrix.columns):
            for j, var2 in enumerate(covariance_matrix.columns):
                if i <= j:  # Include diagonal and upper triangle only
                    covariance_value = covariance_matrix.iloc[i, j]
                    covariance = CpkResultCovariance(
                        model=self.model,
                        variable_1=var1,
                        variable_2=var2,
                        covariance=covariance_value
                    )
                    covariances.append(covariance)

        return covariances

    def _get_param_by_name(self, param_name: str) -> float:
        """Get parameter value by name.
        
        Args:
            param_name: Name of parameter to retrieve
            
        Returns:
            Parameter value
            
        Raises:
            ValueError: If parameter name not found
        """
        param_map = {
            'A': self.A,
            'alpha': self.alpha,
            'B': self.B,
            'beta': self.beta
        }

        if param_name not in param_map:
            raise ValueError(f"Parameter '{param_name}' not found")

        value = param_map[param_name]
        if value is None:
            raise ValueError(f"Parameter '{param_name}' is None")

        return value
