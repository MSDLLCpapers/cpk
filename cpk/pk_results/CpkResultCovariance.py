class CpkResultCovariance:
    """Represents the covariance between two pharmacokinetic parameters.
    
    Used to store parameter uncertainty relationships from regression analysis.
    """

    def __init__(self,
                 model: str,
                 variable_1: str,
                 variable_2: str,
                 covariance: float) -> None:
        """Initialize a covariance result.
        
        Args:
            model: Compartmental model type ('one_comp' or 'two_comp')
            variable_1: Name of the first parameter
            variable_2: Name of the second parameter  
            covariance: Covariance value between the parameters
        """
        self.model: str = model
        self.variable_1: str = variable_1
        self.variable_2: str = variable_2
        self.covariance: float = covariance
