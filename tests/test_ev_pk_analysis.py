import unittest

from cpk.pk_results.EvCpkResult import EvCpkResult
from cpk.pk_analysis.EvPkAnalysis import EvPkAnalysis
from cpk.pk_analysis.Sample import Sample


class EvPkAnalysisTest(unittest.TestCase):

    def setUp(self) -> None:
        self.study = EvPkAnalysis(dose=0.006666667)
        self.study.compound_id = "L-001264786-002X"
        self.study.concentration_unit = "UM"
        self.study.parent_weight = 150000
        self.study.samples = [
            Sample(sample_order=1, sample_time=1, concentration=0.00022735),
            Sample(sample_order=2, sample_time=4, concentration=0.00296818),
            Sample(sample_order=3, sample_time=7, concentration=0.00692576),
            Sample(sample_order=4, sample_time=24, concentration=0.01869664),
            Sample(sample_order=5, sample_time=72, concentration=0.02622523),
            Sample(sample_order=6, sample_time=96, concentration=0.02769278),
            Sample(sample_order=7, sample_time=168, concentration=0.02575901)]
        self.study.init_study()

    def tearDown(self) -> None:
        pass

    def test_run_pk_analysis_should_return_correct_results(self):
        test_study = self.study
        test_study.run_pk_analysis()
        one_comp_result = test_study.results[0]
        two_comp_result = test_study.results[1]
        self.assertEqual(2, len(test_study.results))
        self.assertIsInstance(one_comp_result, EvCpkResult)
        self.assertIsInstance(two_comp_result, EvCpkResult)
        self.assertEqual("one_comp", test_study.best_model)

        self.assertEqual('1/Y', one_comp_result.best_weight)

        self.assertAlmostEqual(0.005828, one_comp_result.best_result_stat, places=3)
        self.assertAlmostEqual(0.005828, one_comp_result.best_result_stat, places=3)
        self.assertAlmostEqual(4.008137e-06, one_comp_result.cl, places=3)
        self.assertAlmostEqual(0.001077, one_comp_result.v1, places=3)
        self.assertIsNone(one_comp_result.v2)
        self.assertIsNone(one_comp_result.cl2)
        self.assertAlmostEqual(0.0198189, one_comp_result.ka, places=1)

        self.assertIsInstance(two_comp_result, EvCpkResult)
        self.assertEqual('1/Y', two_comp_result.best_weight)
        self.assertAlmostEqual(0.005783, two_comp_result.best_result_stat, places=3)
        self.assertAlmostEqual(5.935694231431794e-13, two_comp_result.cl, places=3)
        self.assertAlmostEqual(0.0007301226397673034, two_comp_result.v1, places=3)
        self.assertAlmostEqual(0.0018069611479658867, two_comp_result.v2, places=3)
        self.assertAlmostEqual(7.337075625113297e-06, two_comp_result.cl2, places=3)
        self.assertAlmostEqual(0.014106713417830041, two_comp_result.ka, places=3)
        self.assertAlmostEqual(-66.17152710304197, two_comp_result.aicc, places=1)

    def test_run_one_comp_regression_should_return_correct_results(self):
        test_study = self.study
        test_study._set_empirical_initial_params()
        test_study._fix_np_times_and_concentrations()
        test_study._run_ev_regression("one_comp")
        result = test_study.results[0]
        self.assertEqual(1, len(test_study.results))
        self.assertIsInstance(result, EvCpkResult)
        self.assertEqual('1/Y', result.best_weight)
        self.assertAlmostEqual(0.005828, result.best_result_stat, places=3)
        self.assertAlmostEqual(4.008137e-06, result.cl, places=3)
        self.assertAlmostEqual(0.001077, result.v1, places=3)
        self.assertIsNone(result.v2)
        self.assertIsNone(result.cl2)
        self.assertAlmostEqual(0.01981, result.ka, places=1)

    def test_run_two_comp_regression_should_return_correct_results(self):
        test_study = self.study
        test_study._set_empirical_initial_params()
        test_study._fix_np_times_and_concentrations()
        test_study._run_ev_regression("two_comp")
        result = test_study.results[0]
        self.assertEqual(1, len(test_study.results))
        self.assertIsInstance(result, EvCpkResult)
        self.assertEqual('1/Y', result.best_weight)
        self.assertAlmostEqual(0.005783, result.best_result_stat, places=3)
        self.assertAlmostEqual(5.935694231431794e-13, result.cl, places=3)
        self.assertAlmostEqual(0.0007301226397673034, result.v1, places=3)
        self.assertAlmostEqual(0.0018069611479658867, result.v2, places=3)
        self.assertAlmostEqual(7.337075625113297e-06, result.cl2, places=3)
        self.assertAlmostEqual(0.014106713417830041, result.ka, places=3)
        self.assertAlmostEqual(-66.17152710304197, result.aicc, places=1)

    def test_get_extravascular_one_comp_should_return_correct_result(self):
        test_study = self.study
        test_study._set_empirical_initial_params()
        test_study._fix_np_times_and_concentrations()
        result = test_study._get_extravascular_comp_result(weight='1/Y', model="one_comp")
        self.assertAlmostEqual(0.000601, result['cl'], places=2)
        self.assertAlmostEqual(0.15563, result['v1'], places=1)
        self.assertIsNone(result['v2'])
        self.assertIsNone(result['cl2'])
        self.assertAlmostEqual(0.019818, result['ka'], places=1)

    def test_get_extravascular_two_comp_should_return_correct_result(self):
        test_study = self.study
        test_study._set_empirical_initial_params()
        test_study._fix_np_times_and_concentrations()
        result = test_study._get_extravascular_comp_result(weight='1/Y', model="two_comp")
        self.assertAlmostEqual(8.858507e-11, result['cl'], places=3)
        self.assertAlmostEqual(0.109518, result['v1'], places=3)
        self.assertAlmostEqual(0.271043, result['v2'], places=3)
        self.assertAlmostEqual(0.001101, result['cl2'], places=3)
        self.assertAlmostEqual(0.014107, result['ka'], places=3)
        self.assertAlmostEqual(-66.1715, result['aicc'], places=1)

    def test_set_empirical_initial_params_should_return_correct_result(self):
        test_study = self.study
        test_study._set_empirical_initial_params()
        one_comp_initial_params = test_study.initial_params["one_comp"]
        two_comp_initial_params = test_study.initial_params["two_comp"]
        self.assertEqual(3, len(one_comp_initial_params))
        self.assertEqual(5, len(two_comp_initial_params))
        self.assertAlmostEqual(0.001715, one_comp_initial_params[0], places=3)
        self.assertAlmostEqual(0.001715, two_comp_initial_params[0], places=3)
        self.assertAlmostEqual(0.240736, one_comp_initial_params[1], places=3)
        self.assertAlmostEqual(0.240736, two_comp_initial_params[1], places=3)
        self.assertAlmostEqual(0.120368, two_comp_initial_params[2], places=3)
        self.assertAlmostEqual(0.000428, two_comp_initial_params[3], places=3)
        self.assertAlmostEqual(0.03125, one_comp_initial_params[2], places=3)
        self.assertAlmostEqual(0.03125, two_comp_initial_params[4], places=3)

    def test_residual_ev_one_comp_should_return_correct_result(self):
        test_study = self.study
        test_study._set_empirical_initial_params()
        test_study._fix_np_times_and_concentrations()
        results = test_study._residual_ev(test_study.initial_params["one_comp"], '1/Y', "one_comp")
        self.assertAlmostEqual(-9.99999000e-07, results[0], places=3)
        self.assertAlmostEqual(4.12285514e-02, results[1], places=3)
        self.assertAlmostEqual(4.38485865e-03, results[2], places=3)
        self.assertAlmostEqual(-1.95029628e-02, results[3], places=3)
        self.assertAlmostEqual(-3.95495061e-02, results[4], places=3)
        self.assertAlmostEqual(-5.26714002e-02, results[5], places=3)
        self.assertAlmostEqual(-6.83721993e-02, results[6], places=3)
        self.assertAlmostEqual(-9.41467675e-02, results[7], places=3)

    def test_residual_ev_two_comp_should_return_correct_result(self):
        test_study = self.study
        test_study._set_empirical_initial_params()
        test_study._fix_np_times_and_concentrations()
        results = test_study._residual_ev(test_study.initial_params["two_comp"], '1/Y', "two_comp")
        self.assertAlmostEqual(-9.99999000e-07, results[0], places=3)
        self.assertAlmostEqual(4.11783554e-02, results[1], places=3)
        self.assertAlmostEqual(4.17329021e-03, results[2], places=3)
        self.assertAlmostEqual(- 1.99062270e-02, results[3], places=3)
        self.assertAlmostEqual(-4.17246409e-02, results[4], places=3)
        self.assertAlmostEqual(-6.03302162e-02, results[5], places=3)
        self.assertAlmostEqual(-7.74997158e-02, results[6], places=3)
        self.assertAlmostEqual(-1.03814078e-01, results[7], places=3)

    def test_calculate_expected_one_comp_conc_should_return_correct_result(self):
        test_study = self.study
        test_study.run_comp_regression()
        self.assertAlmostEqual(0.00084483, test_study.calculate_expected_one_comp_conc(1), places=3)
        self.assertAlmostEqual(0.00325821, test_study.calculate_expected_one_comp_conc(4), places=3)
        self.assertAlmostEqual(0.00549871, test_study.calculate_expected_one_comp_conc(7), places=3)
        self.assertAlmostEqual(0.01541212, test_study.calculate_expected_one_comp_conc(24), places=3)
        self.assertAlmostEqual(0.02715923, test_study.calculate_expected_one_comp_conc(72), places=3)
        self.assertAlmostEqual(0.02830341, test_study.calculate_expected_one_comp_conc(96), places=3)
        self.assertAlmostEqual(0.02536419, test_study.calculate_expected_one_comp_conc(168), places=3)

    def test_calculate_expected_two_comp_conc_should_return_correct_result(self):
        test_study = self.study
        test_study.run_comp_regression()
        self.assertAlmostEqual(0.00084841, test_study.calculate_expected_two_comp_conc(1), places=3)
        self.assertAlmostEqual(0.00327324, test_study.calculate_expected_two_comp_conc(4), places=3)
        self.assertAlmostEqual(0.00552573, test_study.calculate_expected_two_comp_conc(7), places=3)
        self.assertAlmostEqual(0.01549342, test_study.calculate_expected_two_comp_conc(24), places=3)
        self.assertAlmostEqual(0.02711945, test_study.calculate_expected_two_comp_conc(72), places=3)
        self.assertAlmostEqual(0.02815001, test_study.calculate_expected_two_comp_conc(96), places=3)
        self.assertAlmostEqual(0.02548354, test_study.calculate_expected_two_comp_conc(168), places=3)
