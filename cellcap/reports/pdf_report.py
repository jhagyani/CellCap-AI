from io import BytesIO
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.units import mm

def build_pdf(summary, results, selected_cell=None, rca=None):
    buff=BytesIO(); doc=SimpleDocTemplate(buff,pagesize=landscape(A4),rightMargin=14*mm,leftMargin=14*mm,topMargin=13*mm,bottomMargin=13*mm)
    styles=getSampleStyleSheet(); styles.add(ParagraphStyle(name='SmallCell',parent=styles['BodyText'],fontSize=7,leading=9))
    story=[Paragraph('CellCap AI | RAN Capacity Intelligence Report',styles['Title']),
           Paragraph('Predict. Diagnose. Optimize. | Synthetic or user-provided KPI analysis',styles['Normal']),Spacer(1,8*mm)]
    data=[['Cells screened','High risk','Watch / low','Threshold'],[str(summary['cells']),str(summary['high']),str(summary['other']),f"{summary['threshold']:.1f}%"]]
    t=Table(data,colWidths=[55*mm]*4);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#10294A')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('BACKGROUND',(0,1),(-1,1),colors.HexColor('#E8F0FA')),('GRID',(0,0),(-1,-1),.4,colors.HexColor('#B8C8DA')),('ALIGN',(0,0),(-1,-1),'CENTER'),('PADDING',(0,0),(-1,-1),8)]));story += [t,Spacer(1,7*mm),Paragraph('Cell forecast screening',styles['Heading2'])]
    cols=['Cell','Tech','Risk','Peak PRB %','Days over','Model','Holdout MAE']
    rows=[cols]
    for _,r in results.iterrows(): rows.append([str(r.cell_id),str(r.technology),str(r.risk),f'{r.predicted_peak_bh_dl_prb_pct:.1f}',str(r.forecast_congested_days),str(r.selected_model),f'{r.holdout_mae_pp:.2f}'])
    table=Table(rows,repeatRows=1,colWidths=[38*mm,22*mm,20*mm,25*mm,22*mm,42*mm,25*mm])
    table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#173B64')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('GRID',(0,0),(-1,-1),.35,colors.HexColor('#C4D0DE')),('FONTSIZE',(0,0),(-1,-1),8),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F1F5FA')]),('PADDING',(0,0),(-1,-1),5)]));story += [table,Spacer(1,6*mm)]
    if selected_cell and rca:
        story += [Paragraph(f'Engineering review | {selected_cell}',styles['Heading2']),Paragraph('Risk: '+rca['risk'],styles['BodyText'])]
        for title,key in [('Evidence-backed signals','evidence'),('Recommended investigations','actions')]:
            story.append(Paragraph(title,styles['Heading3']))
            for item in rca[key]: story.append(Paragraph('• '+item,styles['BodyText']))
        story.append(Paragraph(rca['caveat'],styles['Italic']))
    story += [Spacer(1,6*mm),Paragraph('Method note: Forecasts are screening estimates. Holdout metrics describe the reserved historical test window, not guaranteed future accuracy. Scenario simulations are first-order sensitivity estimates, not network-level RF predictions.',styles['SmallCell'])]
    doc.build(story); return buff.getvalue()
