import unittest
from unittest.mock import MagicMock

import numpy as np
from lmfit import Parameters

from cpk.pk_results.IvCpkResult import IvCpkResult
from cpk.pk_analysis.IvPkAnalysis import IvPkAnalysis
from cpk.pk_analysis.Sample import Sample


class IvPkAnalysisTest(unittest.TestCase):

    def setUp(self) -> None:
        self.params = Parameters()
        self.params.add('A', value=28.674375400525772)
        self.params.add('B', value=1.752814460266121)
        self.params.add('alpha', value=8.828465236752994)
        self.params.add('beta', value=2.0691169489337113)
        self.study = IvPkAnalysis(dose=2.0)
        self.study.compound_id = "L-001264786-002X"
        self.study.concentration_unit = "UM"
        self.study.parent_weight = 346.386
        self.study.samples = [
            Sample(sample_order=1, sample_time=0.01667, concentration=27.7478),
            Sample(sample_order=2, sample_time=0.25, concentration=3.7441),
            Sample(sample_order=3, sample_time=0.5, concentration=1.0867),
            Sample(sample_order=4, sample_time=1.0, concentration=0.2339),
            Sample(sample_order=5, sample_time=1.5, concentration=0.0643),
            Sample(sample_order=6, sample_time=2.0, concentration=0.0315)]
        self.study.times = [0.01667, 0.25, 0.5, 1.0, 1.5, 2.0]
        self.study.concentrations = [27.7478, 3.7441, 1.0867, 0.2339, 0.0643, 0.0315]
        one_comp_covar = np.array([[27.330112459609765, 1.8251232858034416],
                                   [1.8251232858034419, 0.19939000162178044]])
        self.result_one_comp = IvCpkResult(
            model="one_comp",
            A=10.429893725660888,
            B=None,
            alpha=3.2271621645099904,
            beta=None,
            aic=-1.6376782049070036,
            bic=-2.0541592664508936,
            stderr_A=5.227821004932147,
            stderr_B=None,
            stderr_alpha=0.4465310757626847,
            stderr_beta=None,
            study_parent_weight=self.study.parent_weight,
            study_dose=self.study.dose,
            len_samples=10,
            t_max=max([s.sample_time for s in self.study.samples]),
            params_covariance=one_comp_covar,
            param_names=['A', 'alpha']
        )
        two_comp_covar = np.array([[0.6256608450632303, 0.2201827599241752, 0.3412108208042067, 0.7066903843316045],
                                   [0.22018275992417513, 0.08339294044383302, 0.09898465221590594, 0.2385727414664849],
                                   [0.34121082080420434, 0.09898465221590508, 41.06408527100329, 5.034841397624174],
                                   [0.7066903843316042, 0.2385727414664848, 5.034841397624178, 1.9624220744057534]])
        self.result_two_comp = IvCpkResult(
            model="two_comp",
            A=28.67493126026383,
            B=1.7528006178020306,
            alpha=8.82851863457487,
            beta=2.0691119085093215,
            aic=-17.54859223842162,
            bic=-18.3815543615094,
            stderr_A=6.5449522770828565,
            stderr_B=0.8933976186900815,
            stderr_alpha=1.661310176517952,
            stderr_beta=0.3205928607827344,
            study_parent_weight=self.study.parent_weight,
            study_dose=self.study.dose,
            len_samples=10,
            t_max=max([s.sample_time for s in self.study.samples]),
            params_covariance=two_comp_covar,
            param_names=['A', 'alpha', 'B', 'beta']
        )

    def tearDown(self) -> None:
        pass

    def test_run_pk_analysis_should_return_correct_results(self):
        test_study = self.study
        test_study.run_pk_analysis()
        self.assertEqual("Processed: high uncertainty in data regression", test_study.processing_status)
        self.assertEqual("one_comp", test_study.best_model)
        result_0 = test_study.results[0]
        self.assertIsInstance(result_0, IvCpkResult)
        self.assertEqual(10.43, round(result_0.A, 2))
        self.assertEqual(3.23, round(result_0.alpha, 2))
        self.assertEqual(None, result_0.B)
        self.assertEqual(None, result_0.beta)
        self.assertEqual(None, result_0.Q)
        self.assertEqual(0.55, round(result_0.V1, 2))
        self.assertEqual(None, result_0.V2)
        self.assertEqual(-1.64, round(result_0.aic, 2))
        self.assertEqual(-2.05, round(result_0.bic, 2))
        self.assertEqual(0.03, round(result_0.cl, 2))
        self.assertEqual(3.23, round(result_0.k10, 2))
        self.assertEqual(None, result_0.k12)
        self.assertEqual(None, result_0.k21)
        self.assertEqual("one_comp", result_0.model)
        self.assertEqual(5.23, round(result_0.stderr_A, 2))
        self.assertEqual(0.45, round(result_0.stderr_alpha, 2))
        self.assertEqual(None, result_0.stderr_B)
        self.assertEqual(None, result_0.stderr_beta)

        result_1 = test_study.results[1]
        self.assertIsInstance(result_1, IvCpkResult)
        self.assertAlmostEqual(28.68, round(result_1.A, 2), places=1)
        self.assertEqual(8.83, round(result_1.alpha, 2))
        self.assertEqual(1.75, round(result_1.B, 2))
        self.assertEqual(2.07, round(result_1.beta, 2))
        self.assertEqual(0.00, round(result_1.Q, 2))
        self.assertEqual(0.19, round(result_1.V1, 2))
        self.assertEqual(0.08, round(result_1.V2, 2))
        self.assertEqual(-17.55, round(result_1.aic, 2))
        self.assertEqual(-18.38, round(result_1.bic, 2))
        self.assertEqual(0.02, round(result_1.cl, 2))
        self.assertEqual(7.43, round(result_1.k10, 2))
        self.assertEqual(1.01, round(result_1.k12, 2))
        self.assertEqual(2.46, round(result_1.k21, 2))
        self.assertEqual("two_comp", result_1.model)
        self.assertEqual(6.41, round(result_1.stderr_A, 2))
        self.assertEqual(1.4, round(result_1.stderr_alpha, 2))
        self.assertEqual(0.79, round(result_1.stderr_B, 2))
        self.assertEqual(0.29, round(result_1.stderr_beta, 2))

    def test_run_pk_analysis_with_no_outlier_and_no_uncertainty_should_return_correct_processing_status(self):
        test_study = self.study
        one_comp_result = self.result_one_comp
        two_comp_result = self.result_two_comp
        two_comp_result.A = 10
        two_comp_result.stderr_A = 1
        two_comp_result.alpha = 10
        two_comp_result.stderr_alpha = 1
        two_comp_result.B = 10
        two_comp_result.stderr_B = 1
        two_comp_result.beta = 10
        two_comp_result.stderr_beta = 1
        test_study.results = [one_comp_result, two_comp_result]
        test_study.get_best_model = MagicMock(return_value="two_comp")
        test_study.was_outlier_detected_and_removed = MagicMock(return_value=False)
        test_study.run_pk_analysis()
        self.assertEqual("two_comp", test_study.best_model)
        self.assertEqual("Processed: better rollback to 1-c", test_study.processing_status)

    def test_run_pk_analysis_with_no_outlier_with_uncertainty_and_one_comp_should_return_correct_processing_status(self):
        test_study = self.study
        one_comp_result = self.result_one_comp
        two_comp_result = self.result_two_comp
        one_comp_result.A = 10
        one_comp_result.stderr_A = 5
        one_comp_result.alpha = 10
        one_comp_result.stderr_alpha = 5
        test_study.results = [one_comp_result, two_comp_result]
        test_study.get_best_model = MagicMock(return_value="one_comp")
        test_study.was_outlier_detected_and_removed = MagicMock(return_value=False)
        test_study.run_pk_analysis()
        self.assertEqual("one_comp", test_study.best_model)
        self.assertEqual("Processed: high uncertainty in data regression", test_study.processing_status)

    def test_run_pk_analysis_with_no_outlier_and_uncertainty_in_beta_should_return_correct_processing_status(self):
        test_study = self.study
        one_comp_result = self.result_one_comp
        two_comp_result = self.result_two_comp
        two_comp_result.A = 10
        two_comp_result.stderr_A = 1
        two_comp_result.alpha = 10
        two_comp_result.stderr_alpha = 1
        two_comp_result.B = 10
        two_comp_result.stderr_B = 1
        two_comp_result.beta = 10
        two_comp_result.stderr_beta = 5
        test_study.results = [one_comp_result, two_comp_result]
        test_study.get_best_model = MagicMock(return_value="two_comp")
        test_study.was_outlier_detected_and_removed = MagicMock(return_value=False)
        test_study.run_pk_analysis()
        self.assertEqual("two_comp", test_study.best_model)
        self.assertEqual("Processed: better rollback to 1-c", test_study.processing_status)

    def test_run_pk_analysis_with_no_outlier_and_uncertainty_in_B_and_beta_should_return_correct_processing_status(self):
        test_study = self.study
        one_comp_result = self.result_one_comp
        two_comp_result = self.result_two_comp
        two_comp_result.A = 10
        two_comp_result.stderr_A = 1
        two_comp_result.alpha = 10
        two_comp_result.stderr_alpha = 1
        two_comp_result.B = 10
        two_comp_result.stderr_B = 5
        two_comp_result.beta = 10
        two_comp_result.stderr_beta = 5
        test_study.results = [one_comp_result, two_comp_result]
        test_study.get_best_model = MagicMock(return_value="two_comp")
        test_study.was_outlier_detected_and_removed = MagicMock(return_value=False)
        test_study.run_pk_analysis()
        self.assertEqual("two_comp", test_study.best_model)
        self.assertEqual("Processed: better rollback to 1-c", test_study.processing_status)

    def test_run_pk_analysis_with_no_outlier_and_uncertainty_in_A_B_and_beta_should_return_correct_processing_status(
            self):
        test_study = self.study
        one_comp_result = self.result_one_comp
        two_comp_result = self.result_two_comp
        two_comp_result.A = 10
        two_comp_result.stderr_A = 5
        two_comp_result.alpha = 10
        two_comp_result.stderr_alpha = 1
        two_comp_result.B = 10
        two_comp_result.stderr_B = 5
        two_comp_result.beta = 10
        two_comp_result.stderr_beta = 5
        test_study.results = [one_comp_result, two_comp_result]
        test_study.was_outlier_detected_and_removed = MagicMock(return_value=False)
        test_study.get_best_model = MagicMock(return_value="two_comp")
        test_study.run_pk_analysis()
        self.assertEqual("two_comp", test_study.best_model)
        self.assertEqual("Processed: better rollback to 1-c", test_study.processing_status)

    def test_run_pk_analysis_with_outliers_should_return_correct_processing_status(self):
        test_study = self.study
        test_study.with_outliers = True
        test_study.run_pk_analysis()
        self.assertEqual("one_comp", test_study.best_model)
        self.assertEqual("Processed with outlier removed", test_study.processing_status)

    def test_run_pk_analysis_without_enough_samples_and_no_outliers_should_return_correct_processing_status(self):
        test_study = self.study
        test_study.samples = test_study.samples[:4]
        test_study.run_pk_analysis()
        self.assertEqual(None, test_study.best_model)
        self.assertEqual("Unprocessed: Not enough samples", test_study.processing_status)

    def test_run_pk_analysis_without_enough_samples_and_with_outliers_should_return_correct_processing_status(self):
        test_study = self.study
        test_study.samples = test_study.samples[:4]
        test_study.with_outliers = True
        test_study.run_pk_analysis()
        self.assertEqual(None, test_study.best_model)
        self.assertEqual("Unprocessed: Outlier removed and not enough samples", test_study.processing_status)

    def test_calculate_one_comp_conc_should_return_correct_result(self):
        self.study._calculate_one_comp_parameters()
        one_comp_conc = self.study.calculate_expected_one_comp_conc(self.study.samples[0].sample_time)
        self.assertEqual(9.88, round(one_comp_conc, 2))

    def test_calculate_two_comp_conc_should_return_correct_result(self):
        self.study._calculate_two_comp_parameters()
        two_comp_conc = self.study.calculate_expected_two_comp_conc(self.study.samples[0].sample_time)
        self.assertEqual(26.44, round(two_comp_conc, 2))

    def test_calculate_one_comp_params_should_return_correct_result(self):
        self.study._calculate_one_comp_parameters()
        one_comp_reg_result = self.study.get_result_by_model("one_comp")
        self.assertEqual(10.43, round(one_comp_reg_result.A, 2))
        self.assertEqual(3.23, round(one_comp_reg_result.alpha, 2))
        self.assertEqual(None, one_comp_reg_result.B)
        self.assertEqual(None, one_comp_reg_result.beta)
        self.assertEqual(3.23, round(one_comp_reg_result.k10, 2))
        self.assertEqual(None, one_comp_reg_result.k12)
        self.assertEqual(None, one_comp_reg_result.k21)
        self.assertEqual(0.55, round(one_comp_reg_result.V1, 2))
        self.assertEqual(None, one_comp_reg_result.V2)
        self.assertEqual(0.03, round(one_comp_reg_result.cl, 2))
        self.assertEqual(None, one_comp_reg_result.Q)
        self.assertEqual(-1.64, round(one_comp_reg_result.aic, 2))
        self.assertEqual(-2.05, round(one_comp_reg_result.bic, 2))
        self.assertEqual("one_comp", one_comp_reg_result.model)

    def test_calculate_two_comp_params_should_return_correct_result(self):
        self.study._calculate_two_comp_parameters()
        self.study._verify_and_exchange_alpha_beta_values()
        two_comp_reg_result = self.study.get_result_by_model("two_comp")
        self.assertAlmostEqual(28.67, round(two_comp_reg_result.A, 2), places=1)
        self.assertEqual(8.83, round(two_comp_reg_result.alpha, 2))
        self.assertEqual(1.75, round(two_comp_reg_result.B, 2))
        self.assertEqual(2.07, round(two_comp_reg_result.beta, 2))
        self.assertEqual(7.43, round(two_comp_reg_result.k10, 2))
        self.assertEqual(1.01, round(two_comp_reg_result.k12, 2))
        self.assertEqual(2.46, round(two_comp_reg_result.k21, 2))
        self.assertEqual(0.19, round(two_comp_reg_result.V1, 2))
        self.assertEqual(0.08, round(two_comp_reg_result.V2, 2))
        self.assertEqual(0.02, round(two_comp_reg_result.cl, 2))
        self.assertEqual(0.00319, round(two_comp_reg_result.Q, 5))
        self.assertEqual(-17.55, round(two_comp_reg_result.aic, 2))
        self.assertEqual(-18.38, round(two_comp_reg_result.bic, 2))
        self.assertEqual("two_comp", two_comp_reg_result.model)

    def test_one_comp_initial_guess_should_return_correct_result(self):
        A, alpha = self.study._one_comp_initial_guess()
        self.assertEqual(27.75, round(A, 2))
        self.assertEqual(4.12, round(alpha, 2))

    def test_two_comp_initial_guess_should_return_correct_result(self):
        A, B, alpha, beta = self.study._two_comp_initial_guess()
        self.assertEqual(29.3752, round(A, 4))
        self.assertEqual(29.3752, round(B, 4))
        self.assertEqual(3.4190, round(alpha, 4))
        self.assertEqual(3.4190, round(beta, 4))

    def test_one_comp_regression_should_return_correct_result(self):
        resids = self.study._one_comp_regression(self.params)
        expected = [-0.11, -0.17, -1.14, -4.02, -7.14, -10.84]
        self.assertEqual(6, len(resids))

        for i in range(len(resids)):
            self.assertEqual(expected[i], round(resids[i], 2))

    def test_two_comp_regression_should_return_correct_result(self):
        resids = self.study._two_comp_regression(self.params)
        expected = [-0.05, 0.11, -0.11, -0.04, 0.20, -0.12]
        self.assertEqual(6, len(resids))

        for i in range(len(resids)):
            self.assertEqual(expected[i], round(resids[i], 2))

    def test_get_best_model_should_return_correct_result(self):
        test_study = self.study
        one_comp_result = self.result_one_comp
        two_comp_result = self.result_two_comp
        one_comp_result.aicc = 10
        two_comp_result.aicc = 20
        test_study.results = [one_comp_result, two_comp_result]
        self.assertEqual("one_comp", test_study.get_best_model())
        test_study.results[0].aicc = 20
        test_study.results[1].aicc = 10
        self.assertEqual("two_comp", test_study.get_best_model())

    # TODO: Move to Study
    # def test_create_study_should_return_study_with_hash(self):
    #     self.assertEqual('2f7a91d6161cebf076f07da5cd27d8da8e2b35c06fb00105c31192b5906d7f7e', self.study.study_pk)

    def test_get_params_with_high_uncertainty_should_return_empty_list(self):
        test_study = self.study
        one_comp_result = self.result_one_comp
        one_comp_result.A = 10
        one_comp_result.stderr_A = 1
        one_comp_result.alpha = 10
        one_comp_result.stderr_alpha = 1
        test_study.results.append(one_comp_result)
        two_comp_result = self.result_two_comp
        two_comp_result.A = 10
        two_comp_result.stderr_A = 1
        two_comp_result.alpha = 10
        two_comp_result.stderr_alpha = 1
        two_comp_result.B = 10
        two_comp_result.stderr_B = 1
        two_comp_result.beta = 10
        two_comp_result.stderr_beta = 1
        test_study.results.append(two_comp_result)
        test_study.best_model = "two_comp"
        test_study.calculate_params_with_high_uncertainty()
        self.assertEqual(0, len(test_study.params_with_high_uncertainty))

    def test_any_high_uncertainty_with_high_uncertainty_should_return_true(self):
        test_study = self.study
        one_comp_result = self.result_one_comp
        one_comp_result.A = 10
        one_comp_result.stderr_A = 5
        one_comp_result.alpha = 10
        one_comp_result.stderr_alpha = 1
        test_study.results.append(one_comp_result)
        two_comp_result = self.result_two_comp
        two_comp_result.A = 10
        two_comp_result.stderr_A = 5
        two_comp_result.alpha = 10
        two_comp_result.stderr_alpha = 5
        two_comp_result.B = 10
        two_comp_result.stderr_B = 5
        two_comp_result.beta = 10
        two_comp_result.stderr_beta = 5
        test_study.results.append(two_comp_result)
        test_study.best_model = "two_comp"
        test_study.calculate_params_with_high_uncertainty()
        self.assertEqual(4, len(test_study.params_with_high_uncertainty))
        self.assertTrue(any(x == 'A' for x in test_study.params_with_high_uncertainty))
        self.assertTrue(any(x == 'B' for x in test_study.params_with_high_uncertainty))
        self.assertTrue(any(x == 'alpha' for x in test_study.params_with_high_uncertainty))
        self.assertTrue(any(x == 'beta' for x in test_study.params_with_high_uncertainty))
