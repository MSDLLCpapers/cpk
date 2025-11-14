from typing import Optional


class EvCpkResult:
    """Results from extravascular (oral) compartmental pharmacokinetic analysis.
    
    Contains fitted parameters and statistics for oral dosing PK models.
    """

    def __init__(self,
                 model: str,
                 best_weight: str,
                 best_result_stat: Optional[float],
                 aicc: Optional[float],
                 cl: Optional[float],
                 v1: Optional[float],
                 v2: Optional[float],
                 cl2: Optional[float],
                 ka: Optional[float],
                 cl_var: Optional[float],
                 v1_var: Optional[float],
                 v2_var: Optional[float],
                 cl2_var: Optional[float],
                 ka_var: Optional[float]) -> None:
        """Initialize extravascular PK analysis result.
        
        Args:
            model: Compartmental model type ('one_comp' or 'two_comp')
            best_weight: Optimal weighting scheme used in regression
            best_result_stat: Best fit statistic value
            aicc: Akaike Information Criterion (corrected)
            cl: Clearance (L/h/kg)
            v1: Central volume of distribution (L/kg)
            v2: Peripheral volume of distribution (L/kg)
            cl2: Inter-compartmental clearance (L/h/kg)
            ka: Absorption rate constant (1/h)
            cl_var: Variance of clearance parameter
            v1_var: Variance of central volume parameter
            v2_var: Variance of peripheral volume parameter
            cl2_var: Variance of inter-compartmental clearance parameter
            ka_var: Variance of absorption rate parameter
        """
        self.model: str = model
        self.best_weight: str = best_weight
        self.best_result_stat: Optional[float] = best_result_stat
        self.aicc: Optional[float] = aicc
        self.cl: Optional[float] = cl
        self.v1: Optional[float] = v1
        self.v2: Optional[float] = v2
        self.cl2: Optional[float] = cl2
        self.ka: Optional[float] = ka
        self.cl_var: Optional[float] = cl_var
        self.v1_var: Optional[float] = v1_var
        self.v2_var: Optional[float] = v2_var
        self.cl2_var: Optional[float] = cl2_var
        self.ka_var: Optional[float] = ka_var

