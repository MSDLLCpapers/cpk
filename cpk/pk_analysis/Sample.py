from typing import Optional


class Sample:
    """Represents a single pharmacokinetic sample data point.
    
    A sample contains a time point, measured concentration, and space for
    predicted concentrations and residuals from pharmacokinetic models.
    """

    def __init__(self,
                 sample_order: int,
                 sample_time: float,
                 concentration: float) -> None:
        """Initialize a new Sample.
        
        Args:
            sample_order: Order of the sample in the study sequence
            sample_time: Time point when the sample was taken (hours)
            concentration: Measured concentration (μM)
        """
        self.sample_order: int = sample_order
        self.sample_time: float = sample_time
        self.concentration: float = concentration
        self.expected_one_comp_conc: Optional[float] = None
        self.expected_two_comp_conc: Optional[float] = None
        self.one_comp_residual: Optional[float] = None
        self.two_comp_residual: Optional[float] = None

