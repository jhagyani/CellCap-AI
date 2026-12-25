"""Evidence-grounded, offline RAN engineering copilot helpers."""
import pandas as pd

def _safe_float(value):
    try:
        x=float(value)
        return x if pd.notna(x) else None
    except (TypeError,ValueError):
        return None

def _trend(series):
    values=pd.to_numeric(series,errors="coerce").dropna()
    if len(values)<2: return None
    recent=values.tail(min(7,len(values)))
    prior=values.iloc[max(0,len(values)-14):max(0,len(values)-7)]
    if prior.empty: prior=values.head(max(1,len(values)//2))
    if prior.empty: return None
    return float(recent.mean()-prior.mean()),float(prior.mean()),float(recent.mean())

def _trend_text(label,result,unit=""):
    if result is None: return f"{label}: insufficient history for comparison."
    delta,old,new=result
    direction="increased" if delta>0.01 else "decreased" if delta< -0.01 else "was broadly stable"
    return f"{label}: {direction} from {old:.2f}{unit} to {new:.2f}{unit} (change {delta:+.2f}{unit})."

def build_copilot_answer(question,cell_id,group,forecast,evaluation,rca,peer,threshold):
    q=(question or "").strip()
    if not q: raise ValueError("Enter a question to investigate.")
    ql=q.lower()
    def latest(col):
        return _safe_float(group[col].iloc[-1]) if col in group and len(group) else None
    peak=_safe_float(pd.to_numeric(forecast.get("predicted_bh_dl_prb_pct"),errors="coerce").max())
    latest_prb=latest("bh_dl_prb_pct"); latest_traffic=latest("bh_dl_traffic_gb")
    latest_users=latest("bh_active_users"); latest_tp=latest("bh_dl_throughput_mbps")
    prb_trend=_trend(group.get("bh_dl_prb_pct",pd.Series(dtype=float)))
    traffic_trend=_trend(group.get("bh_dl_traffic_gb",pd.Series(dtype=float)))
    users_trend=_trend(group.get("bh_active_users",pd.Series(dtype=float)))
    tp_trend=_trend(group.get("bh_dl_throughput_mbps",pd.Series(dtype=float)))
    drivers=rca.get("drivers",[]) or []; actions=rca.get("actions",[]) or []
    reasons=rca.get("reasons",[]) or []; evidence=rca.get("evidence",[]) or []
    if any(k in ql for k in ["action","recommend","what should","next step","optimi","fix"]):
        intent="actions"; summary=f"Engineering investigation priorities for {cell_id}. These are checks, not automatic parameter changes."
    elif any(k in ql for k in ["forecast","predict","model","future","next week"]):
        intent="forecast"; summary=(f"{cell_id} has a seven-day forecast peak of {peak:.1f}% DL PRB." if peak is not None else "Forecast is unavailable.")
    elif any(k in ql for k in ["peer","neighbor","neighbour","cohort","compare"]):
        intent="peer"; summary="Peer context is a cohort comparison, not a verified RF neighbor relationship."
    elif any(k in ql for k in ["rf","sinr","cqi","bler","retrans","handover","mobility"]):
        intent="rf"; summary="RF and mobility evidence is limited to counters actually present in the workbook."
    else:
        intent="diagnosis"; summary=(f"{cell_id} is classified as {rca.get('risk','Unknown')} risk with a forecast peak of {peak:.1f}% DL PRB." if peak is not None else f"Available evidence for {cell_id} is summarized below.")
    observations=[
        f"Latest observed busy-hour DL PRB: {latest_prb:.1f}%." if latest_prb is not None else "Latest busy-hour DL PRB unavailable.",
        f"Latest busy-hour DL traffic: {latest_traffic:.2f} GB." if latest_traffic is not None else "Latest busy-hour DL traffic unavailable.",
        f"Latest busy-hour active users: {latest_users:.0f}." if latest_users is not None else "Latest active-user count unavailable.",
        f"Latest busy-hour DL user throughput: {latest_tp:.2f} Mbps." if latest_tp is not None else "Latest throughput unavailable.",
        _trend_text("DL PRB trend",prb_trend," pp"),
        _trend_text("DL traffic trend",traffic_trend," GB"),
        _trend_text("Active-user trend",users_trend," users"),
        _trend_text("DL throughput trend",tp_trend," Mbps"),
        f"Forecast peak {peak:.1f}% versus {float(threshold):.1f}% screening threshold; {int(rca.get('days_over_threshold',0) or 0)} forecast days at/above threshold." if peak is not None else "Forecast peak unavailable.",
        f"Selected model: {evaluation.get('selected_model','N/A')}; holdout MAE: {_safe_float(evaluation.get('holdout_mae'))} percentage points."
    ]
    if intent=="forecast": evidence_out=[x for x in observations if "Forecast" in x or "model" in x or "trend" in x]
    elif intent=="peer":
        evidence_out=[]
        if peer and peer.get("available"):
            evidence_out.append(f"Cohort: {peer.get('cohort','N/A')}; peers: {peer.get('peer_count','N/A')}; date: {peer.get('peer_date','N/A')}.")
            comp=peer.get("comparison")
            if isinstance(comp,pd.DataFrame) and not comp.empty: evidence_out += comp.head(8).to_dict(orient="records")
        else: evidence_out.append((peer or {}).get("reason","No comparable cohort available."))
    elif intent=="actions": evidence_out=list(evidence)[:12] or observations[:6]
    else: evidence_out=observations+list(evidence)[:8]
    if intent=="rf":
        cols=[c for c in ["sinr_db","cqi","bler_pct","dl_retx_rate_pct","ho_success_rate_pct"] if c in group.columns]
        evidence_out.append("Optional RF/mobility columns present: "+(", ".join(cols) if cols else "none supplied in this workbook."))
    hypotheses=[f"{d.get('driver','Signal')}: {d.get('evidence','')}" for d in drivers[:10]]+[str(x) for x in reasons[:10]]
    action_out=list(actions)[:10] if intent in ("actions","diagnosis","rf") else []
    caveats=[rca.get("caveat","RCA signals are screening hypotheses, not verified root causes."),
             "Correlation and temporal association do not establish causality. Validate vendor counter definitions, aggregation windows and thresholds before acting."]
    if intent=="peer": caveats.append("Same-site or same-technology peers are not verified RF neighbors.")
    return {"intent":intent,"cell_id":str(cell_id),"summary":summary,"observations":observations,
            "evidence":evidence_out,"hypotheses":hypotheses,"actions":action_out,"caveats":caveats,
            "llm_context":{"question":q,"cell_id":str(cell_id),"risk":rca.get("risk"),"summary":summary,
            "observations":observations,"evidence":evidence_out,"hypotheses":hypotheses,
            "recommended_investigations":action_out,"caveats":caveats}}

def answer_as_markdown(answer):
    lines=[f"### {answer['summary']}","","**Observed KPI context**"]+[f"- {x}" for x in answer["observations"]]
    if answer["evidence"]: lines += ["","**Relevant evidence**"]+[f"- {x}" for x in answer["evidence"]]
    if answer["hypotheses"]: lines += ["","**Potential hypotheses (not confirmed causes)**"]+[f"- {x}" for x in answer["hypotheses"]]
    if answer["actions"]: lines += ["","**Suggested engineering checks**"]+[f"{i}. {x}" for i,x in enumerate(answer["actions"],1)]
    lines += ["","**Limitations**"]+[f"- {x}" for x in answer["caveats"]]
    return "\n".join(lines)
