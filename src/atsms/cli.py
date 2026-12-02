from .config import AnalysisConfig
from .pipeline import run_analysis


def main():
    # Same demonstration series as the original notebook.
    data = [35, 38, 45, 50, 53, 54, 56, 57, 60, 59, 56, 53, 62, 64, 66]
    run_analysis(data, config=AnalysisConfig(), make_plot=True, print_report=True)


if __name__ == "__main__":
    main()
