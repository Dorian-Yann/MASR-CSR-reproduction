"""Generate 80 verified bibliography entries from saved metadata."""
from pathlib import Path
import os
import json,re
from bs4 import BeautifulSoup
ROOT = Path(os.environ.get('CSR_ROOT', str(Path(__file__).resolve().parents[1])))
meta=json.loads((ROOT/'literature/expanded80_crossref.json').read_text())
arxiv={int(re.search(r'(\d+\.\d+)',a['id']).group(1).replace('.','')):a for a in []}

def fmt_authors(items):
 names=[(a.get('given','')+' '+a.get('family','')).strip() for a in (items or [])]
 names=[re.sub(r'\s+',' ',n) for n in names if n.strip()]
 if not names:return ''
 if len(names)>3:return ', '.join(names[:3])+', et al.'
 return ', '.join(names)

def fmt_entry(i,m):
 title=BeautifulSoup(m.get('title',[''])[0],'html.parser').get_text(' ',strip=True)
 authors=fmt_authors(m.get('author'))
 venue=(m.get('container-title') or [''])[0]
 year=(m.get('published') or {}).get('date-parts',[[None]])[0][0]
 tail=''
 if m.get('volume'):tail+=f", vol. {m['volume']}"
 if m.get('issue'):tail+=f", no. {m['issue']}"
 if m.get('page'):tail+=f", pp. {m['page']}"
 if m.get('article-number') and not m.get('page'):tail+=f", Art. {m['article-number']}"
 doi=m.get('DOI')
 return f"[{i}] {authors}, “{title},” *{venue}*{tail}, {year}. DOI: {doi}."

manual={
48:'[48] Y.-Y. Lai, C.-H. Lin, and Z.-C. Leng, “Hyper-Restormer: A General Hyperspectral Image Restoration Transformer for Remote Sensing Imaging,” *arXiv:2312.07016*, 2023.',
57:'[57] J. Lee, D. Jung, S. Lee, J. Park, J. Shin, U. Hwang, and S. Yoon, “Entropy is not Enough for Test-Time Adaptation: From the Perspective of Disentangled Factors,” in *International Conference on Learning Representations*, 2024. arXiv:2403.07366.',
58:'[58] C. K. Mummadi, R. Hutmacher, K. Rambach, E. Levinkov, T. Brox, and J. H. Metzen, “Test-Time Adaptation to Distribution Shift by Confidence Maximization and Input Transformation,” *arXiv:2106.14999*, 2021.',
62:'[62] Z. Hu, Y. Hu, X. Li, S. Tang, and L.-Y. Duan, “Beyond Entropy: Region Confidence Proxy for Wild Test-Time Adaptation,” *arXiv:2505.20704*, 2025.',
67:'[67] J. Han, J. Na, and W. Hwang, “Ranked Entropy Minimization for Continual Test-Time Adaptation,” in *Proceedings of the 42nd International Conference on Machine Learning*, 2025. arXiv:2505.16441.',
68:'[68] J. Liu, S. Yang, P. Jia, M. Lu, Y. Guo, W. Xue, and S. Zhang, “ViDA: Homeostatic Visual Domain Adapter for Continual Test Time Adaptation,” in *International Conference on Learning Representations*, 2024.',
69:'[69] S. Niu, C. Miao, G. Chen, P. Wu, and P. Zhao, “Test-Time Model Adaptation with Only Forward Passes,” *arXiv:2404.01650*, 2024.',
76:'[76] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On Calibration of Modern Neural Networks,” in *Proceedings of the 34th International Conference on Machine Learning*, PMLR 70, pp. 1321–1330, 2017.',
79:'[79] S. Holm, “A Simple Sequentially Rejective Multiple Test Procedure,” *Scandinavian Journal of Statistics*, vol. 6, no. 2, pp. 65–70, 1979.',
80:'[80] Z. Nado, S. Padhy, D. Sculley, A. D’Amour, B. Lakshminarayanan, and J. Snoek, “Evaluating Prediction-Time Batch Normalization for Robustness under Covariate Shift,” *arXiv:2006.10963*, 2020.'
}
entries=[]
for i in range(36,81):
 entries.append(manual.get(i,fmt_entry(i,meta[str(i)]['metadata'])))
(ROOT/'paper/bibliography_36_80.md').write_text('\n\n'.join(entries)+'\n')
print('\n\n'.join(entries[:3]));print('generated',len(entries))
