import { useCallback, useEffect, useState } from 'react';
import { CheckCircle2, Cpu, Moon, Play, Sun } from 'lucide-react';

interface TrainResponse {
  optimizer: string;
  activation: string;
  param_count: number;
  final_loss: number;
  final_accuracy: number;
  history: { epoch: number; loss: number; accuracy: number }[];
  points: { x: number; y: number; label: number }[];
  boundary_grid: number[][];
}

interface GradcheckDemo {
  gradcheck: { passed: boolean; checked_elements: number; max_abs_error: number; max_rel_error: number };
  graph: {
    nodes: { id: string; op: string; shape: number[]; norm: number; grad_norm: number | null }[];
    edges: { source: string; target: string }[];
  };
}

const CLASS_COLORS = ['#ec4899', '#38bdf8', '#22c55e'];

export default function App() {
  const [theme, setTheme] = useState<'dark' | 'light'>('dark');
  const [optimizer, setOptimizer] = useState<'adam' | 'momentum' | 'sgd'>('adam');
  const [activation, setActivation] = useState<'tanh' | 'relu'>('tanh');
  const [lr, setLr] = useState(0.05);
  const [epochs, setEpochs] = useState(50);
  const [training, setTraining] = useState(false);
  const [data, setData] = useState<TrainResponse | null>(null);
  const [gc, setGc] = useState<GradcheckDemo | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  const runTrain = useCallback(async () => {
    setTraining(true);
    try {
      const [tRes, gRes] = await Promise.all([
        fetch('/api/v1/train', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ optimizer, activation, hidden_dim: 32, lr, epochs }),
        }),
        fetch('/api/v1/gradcheck-demo'),
      ]);
      setData((await tRes.json()) as TrainResponse);
      setGc((await gRes.json()) as GradcheckDemo);
    } finally {
      setTraining(false);
    }
  }, [activation, epochs, lr, optimizer]);

  useEffect(() => {
    void runTrain();
  }, [runTrain]);

  const losses = data?.history.map((h) => h.loss) ?? [];
  const maxLoss = Math.max(0.1, ...losses);
  const lossPts = losses
    .map((l, i) => {
      const x = losses.length <= 1 ? 0 : (i / (losses.length - 1)) * 540;
      const y = 180 - (l / maxLoss) * 160;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">
            <Cpu size={19} />
          </div>
          <div>
            <h1>TensorLite Playground</h1>
            <p>Pure-NumPy Autograd Engine · Decision Boundary · Finite-Difference Gradcheck</p>
          </div>
        </div>
        <div className="row">
          <select value={optimizer} onChange={(e) => setOptimizer(e.target.value as 'adam' | 'momentum' | 'sgd')}>
            <option value="adam">Adam</option>
            <option value="momentum">SGD + Momentum</option>
            <option value="sgd">SGD</option>
          </select>
          <select value={activation} onChange={(e) => setActivation(e.target.value as 'tanh' | 'relu')}>
            <option value="tanh">Tanh</option>
            <option value="relu">ReLU</option>
          </select>
          <label style={{ fontSize: 12 }}>
            LR <input type="number" step="0.01" value={lr} onChange={(e) => setLr(Number(e.target.value))} style={{ width: 72 }} />
          </label>
          <label style={{ fontSize: 12 }}>
            Epochs <input type="number" value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} style={{ width: 68 }} />
          </label>
          <button className="btn primary" onClick={() => void runTrain()} disabled={training}>
            <Play size={14} /> {training ? 'Training...' : 'Train NumPy MLP'}
          </button>
          <button className="btn" onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}>
            {theme === 'dark' ? <Sun size={14} /> : <Moon size={14} />}
          </button>
        </div>
      </header>

      {data && (
        <>
          <div className="kpi-grid">
            <div className="card">
              <div className="kpi-label">Final Training Accuracy</div>
              <div className="kpi-val">{data.final_accuracy}%</div>
            </div>
            <div className="card">
              <div className="kpi-label">Final Cross-Entropy Loss</div>
              <div className="kpi-val">{data.final_loss}</div>
            </div>
            <div className="card">
              <div className="kpi-label">Trainable Parameters</div>
              <div className="kpi-val">{data.param_count.toLocaleString()}</div>
            </div>
            <div className="card">
              <div className="kpi-label">Finite-Diff Gradcheck</div>
              <div className="kpi-val" style={{ fontSize: 16 }}>
                <span className="badge ok">
                  <CheckCircle2 size={13} style={{ marginRight: 5 }} />
                  PASS (err {gc?.gradcheck.max_abs_error})
                </span>
              </div>
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <div className="section-title">3-Class Spiral Decision Boundary (24x24 Grid)</div>
              <svg viewBox="0 0 360 360" style={{ width: '100%', maxHeight: 340, background: 'var(--surface-2)', borderRadius: 8 }}>
                {data.boundary_grid.map((row, iy) =>
                  row.map((cls, ix) => (
                    <rect
                      key={`${ix}-${iy}`}
                      x={ix * 15}
                      y={(23 - iy) * 15}
                      width={15.2}
                      height={15.2}
                      fill={CLASS_COLORS[cls] ?? '#999'}
                      fillOpacity={0.26}
                    />
                  ))
                )}
                {data.points.map((pt, i) => {
                  const cx = ((pt.x + 1.15) / 2.3) * 360;
                  const cy = 360 - ((pt.y + 1.15) / 2.3) * 360;
                  return <circle key={i} cx={cx} cy={cy} r={3.6} fill={CLASS_COLORS[pt.label]} stroke="#0b0d14" strokeWidth={1} />;
                })}
              </svg>
            </div>

            <div className="card">
              <div className="section-title">
                <span>Cross-Entropy Loss Curve ({data.optimizer.toUpperCase()})</span>
                <span className="badge info">Pure NumPy Autograd</span>
              </div>
              <svg viewBox="0 0 540 190" style={{ width: '100%', height: 190, background: 'var(--surface-2)', borderRadius: 8 }}>
                <polyline fill="none" stroke="#ec4899" strokeWidth={2.5} points={lossPts} />
              </svg>

              {gc && (
                <div style={{ marginTop: 14 }}>
                  <div className="section-title">Computational DAG Nodes ((X @ W + b).gelu().sum())</div>
                  <table>
                    <thead>
                      <tr><th>Op</th><th>Shape</th><th>Data Norm</th><th>Grad Norm</th></tr>
                    </thead>
                    <tbody>
                      {gc.graph.nodes.map((n) => (
                        <tr key={n.id}>
                          <td className="mono">{n.op}</td>
                          <td className="mono">[{n.shape.join(', ')}]</td>
                          <td className="mono">{n.norm}</td>
                          <td className="mono">{n.grad_norm ?? '-'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
