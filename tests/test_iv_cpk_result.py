import unittest
from copy import deepcopy

import numpy as np
import pandas as pd

from cpk.pk_results.IvCpkResult import IvCpkResult
from cpk.pk_analysis.IvPkAnalysis import IvPkAnalysis


class IvCpkResultTest(unittest.TestCase):

    def setUp(self) -> None:
        self.study = IvPkAnalysis(dose=2.0)
        self.study.parent_weight = 346.386
        self.one_comp_covar = np.array([[27.330112459609765, 1.8251232858034416],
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
            len_samples=len(self.study.samples),
            t_max=12,
            params_covariance=self.one_comp_covar,
            param_names=['A', 'alpha']
        )
        self.two_comp_covar = np.array(
            [[0.6256608450632303, 0.2201827599241752, 0.3412108208042067, 0.7066903843316045],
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
            len_samples=len(self.study.samples),
            t_max=12,
            params_covariance=self.two_comp_covar,
            param_names=['A', 'alpha', 'B', 'beta']
        )

    def tearDown(self) -> None:
        pass

    def test_calculate_k10_should_return_correct_result(self):
        self.assertEqual(30.00, round(self.result_one_comp._calculate_k10_vectorized(alpha=30, A=10, B=None, beta=40), 2))
        self.assertEqual(36.00, round(self.result_two_comp._calculate_k10_vectorized(alpha=30, A=10, B=20, beta=40), 2))

    def test_calculate_k12_should_return_correct_result(self):
        result = self.result_two_comp
        self.assertEqual(0.67, round(result._calculate_k12_vectorized(alpha=30, A=10, B=20, beta=40), 2))

    def test_calculate_k21_should_return_correct_result(self):
        result = self.result_two_comp
        self.assertEqual(33.33, round(result._calculate_k21_vectorized(alpha=30, A=10, B=20, beta=40), 2))

    def test_calculate_V1_should_return_correct_result(self):
        result = self.result_two_comp
        result.study_dose = 10
        result.study_parent_weight = 5
        self.assertEqual(40.0, round(result._calculate_V1_vectorized(A=20, B=30), 2))
        result = self.result_one_comp
        result.study_dose = 10
        result.study_parent_weight = 5
        self.assertEqual(100.0, round(result._calculate_V1_vectorized(A=20, B=30), 2))
        result.study_parent_weight = None
        self.assertEqual(None, result._calculate_V1_vectorized(A=20, B=30))

    def test_calculate_V2_should_return_correct_result(self):
        result = self.result_two_comp
        self.assertEqual(6.67, round(result._calculate_V2_vectorized(V1=10, k12=20, k21=30), 2))
        self.assertIsNone(result._calculate_V2_vectorized(V1=None, k12=None, k21=None))
        result = self.result_one_comp
        self.assertIsNone(result._calculate_V2_vectorized(V1=10, k12=20, k21=30))

    def test_calculate_cl_should_return_correct_result(self):
        result = deepcopy(self.result_two_comp)
        self.assertEqual(3.33, round(result._calculate_cl_vectorized(V1=20, k10=10), 2))
        result.study_parent_weight = None
        self.assertEqual(None, result._calculate_cl_vectorized(V1=20, k10=10))

    def test_calculate_Q_should_return_correct_result(self):
        result = self.result_two_comp
        self.assertEqual(3.33, round(result._calculate_Q_vectorized(V1=20, k12=10), 2))
        self.assertIsNone(result._calculate_Q_vectorized(V1=None, k12=None))
        result = self.result_one_comp
        self.assertIsNone(result._calculate_Q_vectorized(V1=10, k12=20))

    def test_calculate_aicc_should_return_correct_result(self):
        result_one_comp = deepcopy(self.result_one_comp)
        result_one_comp.len_samples = 10
        result_one_comp.aic = 1
        self.assertEqual(2.71, round(result_one_comp._calculate_aicc(), 2))

        result_two_comp = deepcopy(self.result_two_comp)
        result_two_comp.len_samples = 10
        result_two_comp.aic = 1
        self.assertEqual(9, round(result_two_comp._calculate_aicc(), 2))

        result_two_comp.aic = None
        self.assertEqual(None, result_two_comp._calculate_aicc())

    def test_calculate_auc_t_should_return_correct_result(self):
        result_one_comp = self.result_one_comp
        self.assertEqual(3.23, round(result_one_comp._calculate_auc_t(6), 2))
        self.assertEqual(3.23, round(result_one_comp._calculate_auc_t(12), 2))

        result_two_comp = self.result_two_comp
        self.assertEqual(4.1, round(result_two_comp._calculate_auc_t(6), 2))
        self.assertEqual(4.1, round(result_two_comp._calculate_auc_t(12), 2))

    def test_calculate_auc_inf_should_return_correct_result(self):
        result_one_comp = self.result_one_comp
        self.assertEqual(3.23, round(result_one_comp._calculate_auc_inf(), 2))

        result_two_comp = self.result_two_comp
        self.assertEqual(4.1, round(result_two_comp._calculate_auc_inf(), 2))

    def test_calculate_mrt_should_return_correct_result(self):
        result_one_comp = self.result_one_comp
        self.assertEqual(0.31, round(result_one_comp._calculate_mrt(), 2))

        result_two_comp = self.result_two_comp
        self.assertEqual(0.19, round(result_two_comp._calculate_mrt(), 2))

    def test_calculate_effective_half_life_should_return_correct_result(self):
        result_one_comp = self.result_one_comp
        self.assertEqual(0.21, round(result_one_comp._calculate_effective_half_life(), 2))

        result_two_comp = self.result_two_comp
        self.assertEqual(0.13, round(result_two_comp._calculate_effective_half_life(), 2))

    def test_calculate_terminal_half_life_should_return_correct_result(self):
        result_one_comp = self.result_one_comp
        self.assertEqual(0.21, round(result_one_comp._calculate_terminal_half_life(), 2))

        result_two_comp = self.result_two_comp
        self.assertEqual(0.33, round(result_two_comp._calculate_terminal_half_life(), 2))

    def test_calculate_covariance_matrix_one_comp_should_return_valid_df(self):
        one_comp_result = deepcopy(self.result_one_comp)
        covariance_matrix = one_comp_result._calculate_covariance_matrix_one_comp(self.one_comp_covar, ['A', 'alpha'])
        self.assertEqual(2, len(covariance_matrix))
        self.assertEqual(2, len(covariance_matrix['V1']))
        self.assertEqual(2, len(covariance_matrix['cl']))
        self.assertTrue(covariance_matrix.equals(covariance_matrix.T))

    def test_calculate_covariance_matrix_one_comp_with_invalid_values_should_return_empty_df(self):
        one_comp_result = deepcopy(self.result_one_comp)
        one_comp_result.study_parent_weight = None
        covariance_matrix = one_comp_result._calculate_covariance_matrix_one_comp(self.one_comp_covar, ['A', 'alpha'])
        self.assertEqual(0, len(covariance_matrix))

    def test_calculate_covariance_matrix_two_comp_should_return_valid_df(self):
        two_comp_result = deepcopy(self.result_two_comp)
        covariance_matrix = two_comp_result._calculate_covariance_matrix_two_comp(self.two_comp_covar, ['A', 'alpha', 'B', 'beta'])
        self.assertEqual(4, len(covariance_matrix))
        self.assertEqual(4, len(covariance_matrix['V1']))
        self.assertEqual(4, len(covariance_matrix['V2']))
        self.assertEqual(4, len(covariance_matrix['cl']))
        self.assertEqual(4, len(covariance_matrix['Q']))
        self.assertTrue(covariance_matrix.equals(covariance_matrix.T))

    def test_calculate_covariance_matrix_two_comp_with_invalid_values_should_return_empty_df(self):
        two_comp_result = deepcopy(self.result_two_comp)
        two_comp_result.study_parent_weight = None
        covariance_matrix = two_comp_result._calculate_covariance_matrix_two_comp(self.two_comp_covar, ['A', 'alpha', 'B', 'beta'])
        self.assertEqual(0, len(covariance_matrix))

    def test_get_one_comp_regression_result_covariances_from_df_should_return_covariances_list(self):
        one_comp_result = deepcopy(self.result_one_comp)
        covariance_matrix = one_comp_result._calculate_covariance_matrix_one_comp(self.one_comp_covar, ['A', 'alpha'])
        covariances = one_comp_result._get_regression_result_covariances_from_df(covariance_matrix)
        indexes = [(item.variable_1, item.variable_2) for item in covariances]
        self.assertEqual(3, len(covariances))
        self.assertIn(('V1', 'V1'), indexes)
        self.assertIn(('V1', 'cl'), indexes)
        self.assertNotIn(('cl', 'V1'), indexes)
        self.assertIn(('cl', 'cl'), indexes)

    def test_get_two_comp_regression_result_covariances_from_df_should_return_covariances_list(self):
        two_comp_result = deepcopy(self.result_two_comp)
        covariance_matrix = two_comp_result._calculate_covariance_matrix_two_comp(self.two_comp_covar, ['A', 'alpha', 'B', 'beta'])
        covariances = two_comp_result._get_regression_result_covariances_from_df(covariance_matrix)
        indexes = [(item.variable_1, item.variable_2) for item in covariances]
        self.assertEqual(10, len(covariances))
        self.assertIn(('V1', 'V1'), indexes)
        self.assertIn(('V1', 'cl'), indexes)
        self.assertNotIn(('cl', 'V1'), indexes)
        self.assertIn(('V1', 'V2'), indexes)
        self.assertNotIn(('V2', 'V1'), indexes)
        self.assertIn(('V1', 'Q'), indexes)
        self.assertNotIn(('Q', 'V1'), indexes)
        self.assertIn(('cl', 'cl'), indexes)
        self.assertIn(('cl', 'V2'), indexes)
        self.assertNotIn(('V2', 'cl'), indexes)
        self.assertIn(('cl', 'Q'), indexes)
        self.assertNotIn(('Q', 'cl'), indexes)
        self.assertIn(('V2', 'V2'), indexes)
        self.assertIn(('V2', 'Q'), indexes)
        self.assertNotIn(('Q', 'V2'), indexes)
        self.assertIn(('Q', 'Q'), indexes)
        for result_covariance in covariances:
            self.assertEqual(covariance_matrix[result_covariance.variable_1][result_covariance.variable_2], result_covariance.covariance)

    def test_get_regression_result_covariances_from_df_with_invalid_values_should_return_empty_list(self):
        one_comp_result = deepcopy(self.result_one_comp)
        covariances = one_comp_result._get_regression_result_covariances_from_df(pd.DataFrame())
        self.assertEqual(0, len(covariances))

    def test_get_param_by_name(self):
        two_comp_result = deepcopy(self.result_two_comp)
        self.assertEqual(two_comp_result.A, two_comp_result._get_param_by_name('A'))
        self.assertEqual(two_comp_result.alpha, two_comp_result._get_param_by_name('alpha'))
        self.assertEqual(two_comp_result.B, two_comp_result._get_param_by_name('B'))
        self.assertEqual(two_comp_result.beta, two_comp_result._get_param_by_name('beta'))
        with self.assertRaises(ValueError):
            two_comp_result._get_param_by_name('not_found')

