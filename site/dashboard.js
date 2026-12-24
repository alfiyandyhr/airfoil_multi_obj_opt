const byId = (id) => document.getElementById(id);
const scatter = byId('scatter');
const profile = byId('profile');
const candidate = byId('candidate');
const cfdImage = byId('cfd-image');
const plotFont = { family: 'system-ui, sans-serif', size: 11, color: '#354b64' };
const axisStyle = { gridcolor: '#e5ecf4', zerolinecolor: '#b9c9db', automargin: true };
const plotConfig = {
  responsive: true,
  displaylogo: false,
  modeBarButtonsToRemove: ['select2d', 'lasso2d'],
};

function designTrace(designs, name, marker) {
  return {
    type: 'scatter', mode: 'markers', name, marker,
    x: designs.map((design) => -design.lift),
    y: designs.map((design) => design.drag),
    customdata: designs.map((design) => design.name),
    hovertemplate: '<b>%{customdata}</b><br>C<sub>D</sub> = %{y:.6f}<br>−C<sub>L</sub> = %{x:.6f}<extra></extra>',
  };
}

function setStatus(element, message) {
  element.textContent = message;
  element.hidden = !message;
}

function reportError(error) {
  setStatus(byId('status'), 'The optimization results could not be displayed. Reload the page to try again.');
  console.error(error);
}

async function startDashboard() {
  const response = await fetch('./data/results.json');
  if (!response.ok) throw new Error(`Results request returned ${response.status}`);
  const { methods, baseline } = await response.json();
  const designs = new Map([baseline, ...Object.values(methods).flat()].map((design) => [design.name, design]));
  const methodControls = document.querySelectorAll('input[name="method"]');
  const selections = new Map([['LHS', 'LHS G5S7']]);
  let method = 'LHS';
  let selected;
  let assetRequest;

  function renderScatter() {
    const entries = methods[method];
    const traces = [
      designTrace(entries.filter((design) => design.feasible), 'Feasible designs', { size: 5, color: '#526c87', opacity: 0.7 }),
      designTrace(entries.filter((design) => !design.feasible), 'Infeasible designs', { size: 8, color: '#526c87', symbol: 'x' }),
      designTrace(entries.slice(0, 100), 'Initial designs', { size: 9, color: '#8846a2', symbol: 'circle-open' }),
      designTrace(entries.filter((design) => design.pareto), 'Non-dominated designs', { size: 8, color: '#ca462d' }),
      designTrace([baseline], 'RAE2822 baseline', { size: 10, color: '#235dab', symbol: 'diamond' }),
      designTrace([selected], 'Selected airfoil', { size: 16, color: '#087253', symbol: 'circle-open', line: { width: 2 } }),
    ];
    return Plotly.react(scatter, traces.filter((trace) => trace.x.length), {
      font: plotFont,
      xaxis: { ...axisStyle, title: { text: 'Negative lift coefficient (−C<sub>L</sub>)', standoff: 8 } },
      yaxis: { ...axisStyle, title: { text: 'Drag coefficient (C<sub>D</sub>)', standoff: 8 } },
      margin: { l: 64, r: 20, t: 22, b: 84 },
      legend: { orientation: 'h', x: 0, y: -0.2, yanchor: 'top' },
      hovermode: 'closest',
      uirevision: method,
    }, plotConfig);
  }

  async function showImage(design, signal) {
    const status = byId('image-status');
    cfdImage.hidden = true;
    setStatus(status, 'Loading CFD image…');
    cfdImage.alt = `CFD result for ${design.name}`;
    cfdImage.src = `./data/${design.asset}.png`;
    try {
      await cfdImage.decode();
      if (signal.aborted) return;
      cfdImage.hidden = false;
      setStatus(status, '');
    } catch (error) {
      if (signal.aborted) return;
      setStatus(status, `Could not load the CFD image for ${design.name}.`);
      console.error(error);
    }
  }

  async function showProfile(design, signal) {
    const status = byId('profile-status');
    profile.hidden = true;
    setStatus(status, 'Loading airfoil profile…');
    try {
      const result = await fetch(`./data/${design.asset}.dat`, { signal });
      if (!result.ok) throw new Error(`Profile request returned ${result.status}`);
      const text = await result.text();
      if (signal.aborted) return;
      const points = text.trim().split(/\r?\n/).map((line) => line.trim().split(/\s+/).map(Number));
      if (points.length < 2 || points.some((point) => point.length !== 2 || !point.every(Number.isFinite))) {
        throw new Error(`Invalid coordinates for ${design.name}`);
      }
      setStatus(status, '');
      profile.hidden = false;
      await Plotly.react(profile, [{
        type: 'scatter', mode: 'lines', x: points.map(([x]) => x), y: points.map(([, y]) => y),
        line: { color: '#215c9f', width: 2 },
        hovertemplate: 'x/c: %{x:.5f}<br>y/c: %{y:.5f}<extra></extra>',
      }], {
        font: plotFont,
        xaxis: { ...axisStyle, title: { text: 'x/c', standoff: 5 }, constrain: 'domain' },
        yaxis: { ...axisStyle, title: { text: 'y/c', standoff: 5 }, scaleanchor: 'x', constrain: 'domain' },
        margin: { l: 44, r: 14, t: 12, b: 39 },
      }, plotConfig);
    } catch (error) {
      if (signal.aborted) return;
      profile.hidden = true;
      setStatus(status, `Could not load the profile for ${design.name}.`);
      console.error(error);
    }
  }

  function selectDesign(name) {
    selected = designs.get(name);
    selections.set(method, name);
    candidate.value = name;
    byId('selected-name').textContent = name === baseline.name ? 'RAE2822 baseline' : name;
    const feasibility = selected.feasible ? 'Feasible design' : 'Infeasible design';
    byId('feasibility').textContent = selected.pareto ? `${feasibility} · Non-dominated` : feasibility;
    byId('drag').textContent = selected.drag.toFixed(6);
    byId('lift').textContent = selected.lift.toFixed(6);
    byId('area').textContent = selected.areaConstraint.toFixed(6);
    byId('violation').textContent = selected.constraintViolation.toFixed(6);
    byId('gf-score').textContent = selected.geometricFeasibility?.toFixed(6) ?? 'Unavailable';
    assetRequest?.abort();
    assetRequest = new AbortController();
    void showImage(selected, assetRequest.signal);
    void showProfile(selected, assetRequest.signal);
    return renderScatter();
  }

  function selectMethod(value) {
    method = value;
    const entries = methods[method];
    candidate.replaceChildren(
      ...entries.map(({ name }) => new Option(name, name)),
      new Option('RAE2822 baseline', baseline.name),
    );
    const preferred = selections.get(method);
    return selectDesign(designs.has(preferred) ? preferred : entries[0].name);
  }

  byId('dashboard').hidden = false;
  await selectMethod(method);
  setStatus(byId('status'), '');
  scatter.on('plotly_click', ({ points }) => {
    const name = points[0]?.customdata;
    if (designs.has(name) && name !== selected.name) selectDesign(name).catch(reportError);
  });
  candidate.addEventListener('change', () => selectDesign(candidate.value).catch(reportError));
  for (const control of methodControls) {
    control.addEventListener('change', () => selectMethod(control.value).catch(reportError));
  }
}

startDashboard().catch(reportError);
