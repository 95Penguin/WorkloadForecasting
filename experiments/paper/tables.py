"""Assemble the final comparison from checked fold tables; keep protocols separate."""
import numpy as np
import pandas as pd
from utils.protocol import ROOT

OUT=ROOT/'results/v16'


def main():
    last = pd.read_csv(OUT/'complete/means.csv').query("scope=='dev' and protocol=='cold'")
    prev = pd.read_csv(OUT.parent/'v15/baselines_cold.csv').rename(
        columns={'z_mae':'zmae','z_rmse':'zrmse','model':'method'})
    cols=['zmae','zrmse','mae','rmse','wape','under']
    def reference(df):
        return df.query("method=='v9'").set_index('dataset').sort_index()[cols]
    np.testing.assert_allclose(reference(last),reference(prev),rtol=1e-6)
    all_scores=pd.concat([prev,last[last.method=='v16']])
    table=all_scores.pivot(index='method',columns='dataset',values=cols)
    table=table.reindex(columns=pd.MultiIndex.from_product([cols,['MQPS','Humas','MicroSS','ChronoGraph']]))
    table.columns=[' '.join(pair) for pair in table.columns]
    table.to_csv(OUT/'paper_cold.csv',na_rep='—')
    print(table.iloc[:,:4].round(6))
    group=pd.read_csv(OUT/'pairs.csv')
    # MicroSS is one entry point with two observation periods.
    group.loc[group.dataset.isin(['Humas','MicroSS']),['lo','hi']]=np.nan
    group.to_csv(OUT/'paper_pairs.csv',index=False)


if __name__=='__main__':
    main()
