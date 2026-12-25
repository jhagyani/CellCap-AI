import os, tempfile, unittest
import numpy as np
import pandas as pd
from cellcap.data.loader import load_workbook, WorkbookValidationError
from cellcap.analytics.busy_hour import derive_busy_hour
from cellcap.forecasting.engine import prepare_cell, evaluate_cell
from cellcap.rca.rules import analyze_cell
from cellcap.analytics.simulator import simulate_capacity
from cellcap.analytics.correlation import analyze_kpi_relationships, build_peer_context
from cellcap.copilot.assistant import build_copilot_answer, answer_as_markdown

ROOT=os.path.dirname(os.path.dirname(__file__))

class CellCapCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.daily,cls.hourly,cls.quality=load_workbook(os.path.join(ROOT,'CellCap_BH_Sample.xlsx'))
        cls.bh=derive_busy_hour(cls.hourly,cls.daily,'Maximum DL traffic')
    def test_original_workbook_loads_and_coverage_audit(self):
        self.assertEqual(self.quality['cells_hourly'],8)
        self.assertGreater(self.quality['hourly_rows_usable'],0)
        self.assertIn('technology',self.bh.columns)
        self.assertIn('coverage_detail',self.quality)
        self.assertTrue((self.quality['coverage_detail'].hours_present<=24).all())
    def test_busy_hour_traffic_maximum(self):
        cell=self.hourly.cell_id.iloc[0]; date=self.hourly[self.hourly.cell_id==cell].date.iloc[0]
        selected=self.bh[(self.bh.cell_id==cell)&(self.bh.date==date)].iloc[0]
        raw=self.hourly[(self.hourly.cell_id==cell)&(self.hourly.date==date)]
        self.assertAlmostEqual(selected.bh_dl_traffic_gb,raw.dl_traffic_gb.max())
    def test_forecast_holdout_and_model_metrics(self):
        g,reason=prepare_cell(self.bh[self.bh.cell_id==self.bh.cell_id.iloc[0]])
        self.assertIsNone(reason)
        ev=evaluate_cell(g)
        self.assertEqual(len(ev['forecast']),7)
        self.assertEqual(len(ev['holdout_actual']),7)
        self.assertGreaterEqual(ev['holdout_mae'],0)
        self.assertIn(ev['selected_model'],['Calendar Ridge','Weekly naive','Traffic-aware Ridge','Random Forest'])
        self.assertGreaterEqual(ev['validation_folds'],1)
        self.assertIn('holdout_bias_pp',ev)
        self.assertIn('Random Forest',ev['model_metrics'])
        self.assertTrue((ev['forecast'].lower_90<=ev['forecast'].predicted_bh_dl_prb_pct).all())
        self.assertTrue((ev['forecast'].upper_90>=ev['forecast'].predicted_bh_dl_prb_pct).all())
    def test_rca_and_capacity_scenario(self):
        g,_=prepare_cell(self.bh[self.bh.cell_id==self.bh.cell_id.iloc[0]])
        ev=evaluate_cell(g); rca=analyze_cell(g,ev['forecast'],80)
        self.assertIn(rca['risk'],['High','Watch','Low'])
        sim=simulate_capacity(ev['forecast'],traffic_growth_pct=20)
        self.assertTrue((sim.scenario_prb_pct>=sim.predicted_bh_dl_prb_pct-1e-9).all())
    def test_insufficient_history_excluded(self):
        g=self.bh[self.bh.cell_id==self.bh.cell_id.iloc[0]].head(20)
        _,reason=prepare_cell(g)
        self.assertEqual(reason,'Insufficient history')
    def test_kpi_relationship_analysis_is_descriptive_and_bounded(self):
        g,_=prepare_cell(self.bh[self.bh.cell_id==self.bh.cell_id.iloc[0]])
        result=analyze_kpi_relationships(g)['pairs']
        self.assertGreater(len(result),0)
        self.assertIn('Pearson r',result.columns)
        finite=result['Pearson r'].dropna()
        self.assertTrue(((finite>=-1)&(finite<=1)).all())
    def test_peer_context_uses_comparable_technology_cohort(self):
        cell=str(self.bh.cell_id.iloc[0])
        peer=build_peer_context(self.bh,cell)
        self.assertIn('available',peer)
        if peer['available']:
            self.assertGreaterEqual(peer['peer_count'],1)
            self.assertIn('KPI',peer['comparison'].columns)
    def test_rca_exposes_driver_and_relationship_fields(self):
        g,_=prepare_cell(self.bh[self.bh.cell_id==self.bh.cell_id.iloc[0]])
        ev=evaluate_cell(g)
        peer=build_peer_context(self.bh,str(g.cell_id.iloc[0]))
        rca=analyze_cell(g,ev['forecast'],80,peer_context=peer)
        self.assertIn('drivers',rca)
        self.assertIn('relationships',rca)
        self.assertIn('caveat',rca)
    def test_rca_priority_score_is_bounded_and_explained(self):
        g,_=prepare_cell(self.bh[self.bh.cell_id==self.bh.cell_id.iloc[0]])
        ev=evaluate_cell(g)
        peer=build_peer_context(self.bh,str(g.cell_id.iloc[0]))
        rca=analyze_cell(g,ev['forecast'],80,peer_context=peer)
        self.assertGreaterEqual(rca['optimization_priority_score'],0)
        self.assertLessEqual(rca['optimization_priority_score'],100)
        self.assertIn('optimization_priority',rca)

    def test_optional_rf_quality_kpi_generates_evidence_signal(self):
        g,_=prepare_cell(self.bh[self.bh.cell_id==self.bh.cell_id.iloc[0]])
        g=g.copy(); g['sinr_db']=3.0
        ev=evaluate_cell(g)
        rca=analyze_cell(g,ev['forecast'],80)
        names=[x['driver'] for x in rca['drivers']]
        self.assertIn('Low SINR',names)

    def test_prepare_cell_rejects_invalid_prb(self):
        g=self.bh[self.bh.cell_id==self.bh.cell_id.iloc[0]].copy()
        g.loc[g.index[0],'bh_dl_prb_pct']=105
        _,reason=prepare_cell(g)
        self.assertEqual(reason,'DL PRB outside 0–100%')

if __name__=='__main__': unittest.main()


class TestAppCacheCallContract(unittest.TestCase):
    def test_cached_analysis_call_uses_declared_keyword(self):
        from pathlib import Path
        source = (Path(__file__).resolve().parents[1] / 'app.py').read_text(encoding='utf-8')
        self.assertIn('def _cached_network_analysis(workbook_bytes: bytes, definition: str, prb_threshold: int, forecast_horizon: int):', source)
        self.assertIn('workbook_bytes, bh_definition, threshold, forecast_horizon=horizon)', source)
        self.assertNotIn('workbook_bytes, bh_definition, threshold, horizon=7)', source)


class EngineeringCopilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.daily,cls.hourly,cls.quality=load_workbook(os.path.join(ROOT,'CellCap_BH_Sample.xlsx'))
        cls.bh=derive_busy_hour(cls.hourly,cls.daily,'Maximum DL traffic')
        cls.group,_=prepare_cell(cls.bh[cls.bh.cell_id==cls.bh.cell_id.iloc[0]])
        cls.ev=evaluate_cell(cls.group)
        cls.peer=build_peer_context(cls.bh,str(cls.group.cell_id.iloc[0]))
        cls.rca=analyze_cell(cls.group,cls.ev['forecast'],80,peer_context=cls.peer)
    def test_diagnosis_answer_uses_cell_evidence(self):
        ans=build_copilot_answer('Why is this cell at congestion risk?',str(self.group.cell_id.iloc[0]),self.group,self.ev['forecast'],self.ev,self.rca,self.peer,80)
        self.assertEqual(ans['intent'],'diagnosis')
        self.assertIn(str(self.group.cell_id.iloc[0]),ans['summary'])
        self.assertTrue(ans['observations'])
    def test_action_question_returns_investigations(self):
        ans=build_copilot_answer('What should I investigate first?',str(self.group.cell_id.iloc[0]),self.group,self.ev['forecast'],self.ev,self.rca,self.peer,80)
        self.assertEqual(ans['intent'],'actions')
        self.assertIsInstance(ans['actions'],list)
    def test_forecast_question_returns_model_context(self):
        ans=build_copilot_answer('How reliable is the forecast?',str(self.group.cell_id.iloc[0]),self.group,self.ev['forecast'],self.ev,self.rca,self.peer,80)
        self.assertEqual(ans['intent'],'forecast')
        self.assertTrue(any('model' in x.lower() for x in ans['evidence']))
    def test_empty_question_rejected(self):
        with self.assertRaises(ValueError):
            build_copilot_answer('',str(self.group.cell_id.iloc[0]),self.group,self.ev['forecast'],self.ev,self.rca,self.peer,80)
    def test_markdown_brief_contains_limitations(self):
        ans=build_copilot_answer('Explain the congestion risk',str(self.group.cell_id.iloc[0]),self.group,self.ev['forecast'],self.ev,self.rca,self.peer,80)
        self.assertIn('Limitations',answer_as_markdown(ans))


    class CopilotFormattingTests(unittest.TestCase):
        def test_markdown_uses_real_newlines_and_bullets(self):
            from cellcap.copilot.assistant import answer_as_markdown
            sample = {'summary':'Cell test summary','observations':['PRB increased'],
                      'evidence':['Forecast above threshold'],'hypotheses':['Possible pressure'],
                      'actions':['Check scheduler counters'],'caveats':['Not a confirmed cause']}
            rendered = answer_as_markdown(sample)
            self.assertIn('\\n', rendered)
            self.assertNotIn('\\\\n', rendered)
            self.assertIn('- PRB increased', rendered)
            self.assertIn('1. Check scheduler counters', rendered)


class ClusterOptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from cellcap.analytics.cluster import build_cluster_summary, build_cluster_scenario
        cls.summary=staticmethod(build_cluster_summary); cls.scenario=staticmethod(build_cluster_scenario)
        cls.daily,cls.hourly,cls.quality=load_workbook(os.path.join(ROOT,'CellCap_BH_Sample.xlsx'))
        cls.bh=derive_busy_hour(cls.hourly,cls.daily,'Maximum DL traffic')
        cls.forecasts={}; rows=[]
        for cid,raw in cls.bh.groupby('cell_id'):
            group,reason=prepare_cell(raw)
            if reason: continue
            ev=evaluate_cell(group); peer=build_peer_context(cls.bh,str(cid))
            rca=analyze_cell(group,ev['forecast'],80,peer_context=peer)
            cls.forecasts[str(cid)]=(group,ev['forecast'],ev,rca)
            rows.append({'cell_id':str(cid),'technology':str(group.technology.iloc[-1]),'risk':rca['risk'],
                         'optimization_priority_score':rca.get('optimization_priority_score',0)})
        cls.results=pd.DataFrame(rows); cls.ids=list(cls.forecasts)[:3]
    def test_cluster_summary(self):
        out=self.summary(self.bh,self.forecasts,self.results,self.ids,80)
        self.assertTrue(out['available']); self.assertEqual(out['summary']['cells'],len(self.ids))
    def test_cluster_scenario_bounds(self):
        out=self.scenario(self.forecasts,self.ids,15,5,10,80)
        self.assertEqual(len(out),len(self.ids)); self.assertTrue(out['Scenario peak PRB (%)'].between(0,100).all())
    def test_empty_cluster(self):
        self.assertFalse(self.summary(self.bh,self.forecasts,self.results,[],80)['available'])


class CongestionHotspotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from cellcap.analytics.hotspots import detect_congestion_hotspots
        cls.detect = staticmethod(detect_congestion_hotspots)
        cls.daily, cls.hourly, cls.quality = load_workbook(os.path.join(ROOT, 'CellCap_BH_Sample.xlsx'))

    def test_hotspots_use_simultaneous_hourly_observations(self):
        out = self.detect(self.hourly, ['LTE_105', 'LTE_106', 'NR_109'], threshold=80, min_concurrent_cells=2)
        self.assertTrue(out['available'])
        self.assertGreater(out['summary']['hotspot_windows'], 0)
        self.assertGreaterEqual(out['summary']['max_concurrent_cells'], 2)
        self.assertIn('Hour', out['events'].columns)

    def test_hotspot_threshold_changes_event_count_monotonically(self):
        low = self.detect(self.hourly, threshold=70, min_concurrent_cells=2)
        high = self.detect(self.hourly, threshold=90, min_concurrent_cells=2)
        self.assertLessEqual(high['summary']['hotspot_windows'], low['summary']['hotspot_windows'])

    def test_hotspot_no_event_is_valid_result(self):
        out = self.detect(self.hourly, ['LTE_108'], threshold=99, min_concurrent_cells=2)
        self.assertTrue(out['available'])
        self.assertEqual(out['summary']['hotspot_windows'], 0)

    def test_hotspot_rejects_single_cell_minimum(self):
        out = self.detect(self.hourly, threshold=80, min_concurrent_cells=1)
        self.assertFalse(out['available'])

    def test_hotspot_handles_missing_required_columns(self):
        out = self.detect(pd.DataFrame({'cell_id': ['A']}))
        self.assertFalse(out['available'])
