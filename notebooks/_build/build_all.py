import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import nb03_06 as a, nb_rest as b
O = Path(__file__).parent.parent
b.nb00(O/"00_Master_Overview.ipynb"); b.nb01(O/"01_Data_Collection.ipynb")
a.nb03(O/"03_Chunking_Experiments.ipynb"); a.nb04(O/"04_Embedding_Experiments.ipynb")
a.nb05(O/"05_Retrieval_Experiments.ipynb"); a.nb06(O/"06_Reranking_Experiments.ipynb")
b.nb07(O/"07_Multimodal_Graph_Table_Understanding.ipynb"); b.nb08(O/"08_Numerical_Reasoning.ipynb")
b.nb09(O/"09_Benchmark_Evaluation.ipynb"); b.nb10(O/"10_Unseen_PDF_Testing.ipynb"); b.nb11(O/"11_Final_Application.ipynb")
print("ok")
