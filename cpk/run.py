import argparse
import pandas as pd
from pathlib import Path
from typing import List, Optional

from .pk_analysis.IvPkAnalysis import IvPkAnalysis
from .pk_analysis.EvPkAnalysis import EvPkAnalysis


def load_samples(sample_times: Optional[List[float]] = None,
                 concentrations: Optional[List[float]] = None,
                 csv_path: Optional[str] = None,
                 sample_time_col: Optional[str] = None,
                 concentration_col: Optional[str] = None) -> pd.DataFrame:
    """Load samples either from provided lists or a CSV file.

    Precedence: if both sample_times and concentrations are provided (and lengths match),
    they are used; otherwise csv_path must be provided.
    """
    if sample_times is not None and concentrations is not None:
        if len(sample_times) != len(concentrations):
            raise ValueError("sample_times and concentrations must have same length")
        return pd.DataFrame({
            'sample_time': sample_times,
            'concentration': concentrations
        })

    if not csv_path:
        raise ValueError("Either sample_times & concentrations or csv_path must be provided")

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(path)
    if sample_time_col not in df.columns or concentration_col not in df.columns:
        raise ValueError(f"CSV must contain columns '{sample_time_col}' and '{concentration_col}'")

    return df.rename(columns={sample_time_col: 'sample_time', concentration_col: 'concentration'})[
        ['sample_time', 'concentration']
    ]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CPK - Compartmental PK analysis tool")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Run command (main functionality)
    run_parser = subparsers.add_parser('run', help='Run compartmental PK analysis')
    group = run_parser.add_mutually_exclusive_group(required=True)

    # Direct data input
    group.add_argument('--sample-times', type=float, nargs='+', help='Sample times (hours)')
    run_parser.add_argument('--concentrations', type=float, nargs='+', help='Concentrations (uM)')

    # CSV input
    group.add_argument('--csv-path', type=str, help='Path to CSV file containing samples')
    run_parser.add_argument('--sample-time-col', type=str, default='sample_time', help='Sample time column name in CSV')
    run_parser.add_argument('--concentration-col', type=str, default='concentration', help='Concentration column name in CSV')

    # PK study params
    run_parser.add_argument('--dose', type=float, required=True, help='Dose (mg/kg)')
    run_parser.add_argument('--parent-weight', type=float, required=True, help='Parent molecular weight (g/mol)')
    run_parser.add_argument('--route', type=str, choices=['IV', 'EV'], default='IV', help='Administration route (iv or ev)')

    # Output options
    run_parser.add_argument('--output-path', type=str, help='Path to save sample-level results CSV')

    # Demo command
    subparsers.add_parser('demo', help='Run a demo analysis with sample data')

    return parser


def run_with_args(args=None) -> Optional[pd.DataFrame]:
    parser = build_arg_parser()
    parsed = parser.parse_args(args=args)

    if parsed.command == 'demo':
        demo()
        return None

    if parsed.command == 'run':
        samples_df = load_samples(
            sample_times=parsed.sample_times,
            concentrations=parsed.concentrations,
            csv_path=parsed.csv_path,
            sample_time_col=parsed.sample_time_col,
            concentration_col=parsed.concentration_col
        )

        if parsed.route == 'IV':
            analysis = IvPkAnalysis.from_df(samples_df=samples_df, dose=parsed.dose, parent_weight=parsed.parent_weight)
        else:
            analysis = EvPkAnalysis.from_df(samples_df=samples_df, dose=parsed.dose, parent_weight=parsed.parent_weight)

        analysis.run_pk_analysis()
        df = analysis.get_samples_dataframe()

        if parsed.output_path:
            Path(parsed.output_path).parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(parsed.output_path, index=False)

        print(df.to_string(index=False))

        return df

    # If no command specified, show help
    parser.print_help()
    return None


def main():
    """Main entry point for the cpk console script."""
    run_with_args()


def demo():
    # Backwards compatible demo run if no CLI usage
    sample_times = [0.0330, 0.0830, 0.2500, 0.5000, 1.0000, 2.0000, 4.0000, 6.0000, 8.0000, 24.0000]
    concentrations = [2.2850, 1.7090, 1.3480, 1.0810, 0.8150, 0.4520, 0.2040, 0.1030, 0.0830, 0.0380]
    df = load_samples(
        sample_times=sample_times,
        concentrations=concentrations
    )
    analysis = IvPkAnalysis.from_df(samples_df=df,
                                    dose=1,
                                    parent_weight=564.5510)
    analysis.run_pk_analysis()
    print(analysis.get_samples_dataframe().to_string(index=False))


if __name__ == "__main__":
    main()
