**AIPI 591: Challenge 4: RL for Impact**

# RL_Bus: Phuket EV Bus Network Design with Reinforcement Learning

### Matana Pornluanprasert

This project studies **reinforcement learning (RL) as one way to determine bus routes**, with Phuket island as the
test case. An RL agent designs an electric bus network whose buses run in mixed traffic. Its aim is to take as many
PCU as possible off congested roads in the peak hour. The reward counts each PCU removed by how congested its road
is, expressed as peak-hour delay saved in PCU-hours, under a fixed budget of buses. Every design is scored in a
traffic model of Phuket, partly calibrated to published counts, surveys and speeds as a desktop exercise
(section 4.5). In that model, travellers choose between the bus and their own mode. The cars, motorbikes and other
vehicles left on the road then choose their routes again, so drivers move onto roads that the switch to the bus has
made less congested (user equilibrium, section 4.2).

The agent is a graph neural network policy trained with masked PPO. It builds up to 10 routes node by node on a
337-node candidate graph of Phuket's roads, and chooses each route's headway. It is compared with the 10 EV bus
routes proposed by Thailand's Office of Transport and Traffic Policy and Planning (OTP)<sup>2</sup>. Only RL is used
to design networks; section 7 explains why.

> **Read this first: what the results do and don't mean**
>
> - **This is a study of the method, not a route plan.** The question is whether RL can design bus networks for a
>   real city's roads, demand and constraints. Phuket is the test case.
> - **The routes are indicative only.** They come from a traffic model, have not been tested in the real world,
>   and should not be taken as recommendations. Whether any of them fits Phuket's real traffic and passengers' needs
>   would need further study.
> - **The traffic model is not calibrated against real traffic.** Only a few island-wide parameters were fitted to
>   published counts and speeds as a desktop exercise (section 4.5). The OD pattern, trips by traveller type and
>   mode shares are not calibrated, and nothing was validated against independent observations.
> - **The OTP benchmark is our reconstruction, not OTP's own figures.** OTP's routes and every PCU, delay and
>   ridership figure for them are derived by this project from the OTP reports<sup>1,2</sup> and other public data.
>   Where information was missing, we filled it with values we judged most appropriate, so our assumptions may not
>   match OTP's, and we may have misread parts of the reports or data (section 10.1).
> - **A score above OTP's is a result inside this model.** It does **not** show that these routes would relieve
>   congestion better than OTP's routes on Phuket's real roads (section 10.3).
> - **The objective is narrow by design:** remove PCU from congested roads in the peak. The routes are **not**
>   designed for the highest ridership, the largest profit or the best IRR (section 1).

**Main results, inside the model** (full model with route capacity limits, 15-baht fare; section 10):

- OTP's 10 routes, as reconstructed here, save **128.4 PCU-h** of peak-hour delay with 175 buses.
- RL networks trained with the first version of the route-shape rules save, averaged over two seeds, 87.9, 106.5,
  120.6, **134.2** and **135.7 PCU-h** at budgets of 150, 200, 250, 300 and 350 buses. The best single networks are
  above OTP's score from 250 buses (130.3, 149.4 and 145.7 PCU-h).
- Even so, routes trained under those rules still zigzagged and drove the same road twice. Stricter rules made most
  training runs collapse. The final networks were therefore cleaned up by hand after training (section 10.6): the best
  300-bus network saves **140.7 PCU-h with 221 buses** and the best 200-bus network 104.6 PCU-h with 157 buses.
- RL needs more buses than OTP for the same saving: 0.47–0.64 PCU-h per bus, against OTP's 0.73.
- Results differ by up to 34 PCU-h between seeds, about as much as between settings, and the fast evaluator used in
  training sometimes ranks networks differently from the full model (section 11.2).

---

## Contents

- [Key Terms](#key-terms)

1. [The Task](#1-the-task)
2. [Literature Grounding](#2-literature-grounding)
3. [Data Sources](#3-data-sources)
4. [Traffic Simulation](#4-traffic-simulation)
5. [Problem Formulation](#5-problem-formulation)
6. [Reward Design](#6-reward-design)
7. [Why Reinforcement Learning](#7-why-reinforcement-learning)
8. [Algorithm and Training Configuration](#8-algorithm-and-training-configuration)
9. [Evaluation Method](#9-evaluation-method)
10. [Results and Evaluation](#10-results-and-evaluation)
11. [Alignment and Safety](#11-alignment-and-safety)
12. [Challenges and Future Work](#12-challenges-and-future-work)
13. [Limitations](#13-limitations)
14. [Files](#14-files)
15. [Ethics Statement](#15-ethics-statement)
16. [Requirements and How to Run the Code](#16-requirements-and-how-to-run-the-code)
17. [References](#17-references)

---

## Key Terms

Plain-language meanings of the traffic and transport terms used in this README, and of the few RL terms specific to
this project.

**How sources are cited.** A superscript number, such as <sup>2</sup>, points to entry 2 in
[References](#17-references); a table or section of that source is given in the text where useful. Values marked
**[M]** are computed by this project's model, with the file that holds them where useful. Values in sections 4–6
without a citation are this project's modelling assumptions or settings.

**Thai years.** Thai sources use the Buddhist Era (BE): BE = CE + 543. So 2567 is 2024, 2568 is 2025 and 2580 is
2037.

### Traffic and transport

| Term | Meaning |
|---|---|
| **PCU** (passenger car unit) | A way to count mixed traffic in "cars' worth" of road space. A car is 1 PCU, a motorbike 0.333 PCU (about a third of a car's road space) and a large bus 2.1 PCU (Department of Highways values). Adding up PCU puts cars, motorbikes, buses and trucks on one scale |
| **PCU-hour (PCU-h)** | One PCU travelling or waiting for one hour. **Delay** in PCU-h is the extra time all vehicles spend because of congestion, compared with an empty road |
| **Delay saved** | How many PCU-h of peak-hour delay a bus network removes, compared with today's network. The main score in this project |
| **PCU trips removed** | The vehicles, counted in PCU, that leave the road in the peak hour because their travellers take the bus |
| **Net PCU-km removed** | PCU × kilometres taken off the road, minus the PCU-km the new buses add |
| **Peak hour** | The busiest hour of the day; here the weekday morning peak |
| **AADT** (annual average daily traffic) | The average number of vehicles passing a counting point per day, over a year |
| **Capacity** | The most traffic a road can pass in an hour, in PCU per hour |
| **V/C** (volume / capacity) | How full a road is: traffic in the hour divided by capacity. At 0.5 the road is half full and flowing; around 0.85–1.0 queues start; above 1.0 more traffic wants to use the road than it can pass |
| **Free-flow speed** | The speed on an empty road |
| **BPR function** | A standard formula for how travel time on a road rises as it fills up: time = free-flow time × (1 + 0.15 × (V/C)^4)<sup>19</sup> |
| **Marginal delay** | The extra delay one more vehicle causes everyone else on a road. It rises steeply with V/C, so removing a vehicle from a jammed road saves far more than removing one from a quiet road |
| **Link, node** | A road section between two junctions (link); a junction or end point (node) |
| **Zone** | A small area that trips start and end in. Here each zone is an H3 hexagon |
| **H3 hexagon** | A cell of H3, a worldwide grid of hexagons<sup>13</sup>. The model uses resolution 8: hexagons of about 0.74 km², about 0.9 km across |
| **Trip-end** | One person arriving at or leaving a place. A trip has two ends |
| **OD pair, OD matrix** | Origin–destination: the pair of zones a trip goes from and to. The OD matrix holds the number of trips for every pair |
| **Four-step model** | The standard way to model travel demand: how many trips each zone makes (generation), where they go (distribution), by which mode (mode choice), and on which roads (assignment)<sup>24</sup> |
| **Gravity model** | A distribution model: more trips go between zones with more activity, and fewer between zones far apart |
| **Mode, mode share** | A way of travelling (car, motorbike, taxi, bus ...), and the share of trips made by it |
| **Logit model, mode choice** | A model that gives the probability a traveller picks the bus over their own mode, from the time and cost of each (section 4.4) |
| **Constant (ASC)** | The part of the bus's attractiveness that time and fare don't explain, such as comfort or reliability |
| **Value of time** | How many baht a traveller would pay to save an hour: the ratio of the time and fare coefficients of the logit model |
| **Generalised time** | Total travel time as a traveller feels it: walk + wait + ride + transfer penalties |
| **Assignment** | Placing the trips of the OD matrix on roads |
| **User equilibrium** | The assignment in which no driver can arrive sooner by changing route<sup>20</sup> |
| **Frank-Wolfe algorithm** | A standard method to compute the user equilibrium<sup>21</sup>. The **relative gap** measures how close it is: smaller is closer |
| **OD matrix estimation (ODME)** | Adjusting the OD matrix so the modelled traffic matches traffic counts<sup>23</sup> |
| **GEH, R²** | Measures of how well modelled traffic matches counts. GEH under 5 is the usual target for a good match<sup>25</sup>; R² = 1 is a perfect match |
| **Floating-car survey** | Speeds measured by a car driven along with the traffic |
| **Occupancy, deadhead** | Persons per vehicle; extra empty running, such as a taxi driving to its next fare |
| **Headway** | Minutes between buses on a route. A 10-minute headway is 6 buses an hour in each direction |
| **Fleet, peak buses** | The buses needed to run every route at its headway in the peak: round-trip time with layover ÷ headway |
| **Songthaew, pothong** | Phuket's existing public transport: songthaew are pick-up trucks with two benches in the back; pothong are the town's small buses |
| **EV bus** | Battery-electric bus. Here OTP's 60-passenger low-floor bus<sup>2 (s. 7.7)</sup> |
| **LRT** | Light rail transit. Phuket's planned line runs from the airport to Chalong<sup>3 (Table 2.2.4-2)</sup> |
| **Ridership** | Passengers carried per day |
| **IRR** | Internal rate of return: an economic or financial measure of a project's return on its cost. Not used here |

### RL terms specific to this project

| Term | Meaning |
|---|---|
| **Best network, greedy network** | The best network found during training (highest return); and the network the trained policy builds when it always takes its most likely action |
| **Fast evaluator, full model** | The quick, approximate scoring used during training (`sim/fast.py`), and the slower full traffic model used to re-score the final networks (`sim/bus.py`) |
| **Route-shape rules** | Masks (or penalties) on loops, branches, directness and repeated road, added to stop the agent from building winding routes (section 11.1) |
| **Collapse** | A training run whose policy learns early to build only a few short routes, using little of the budget, and never recovers |
| **Mandl benchmark, ATT** | A small standard test network (15 nodes) for comparing route-design methods<sup>33</sup>; its score is the average trip time (ATT), lower is better |

### Organisations

| Abbreviation | Organisation |
|---|---|
| **OTP** | Office of Transport and Traffic Policy and Planning, Ministry of Transport |
| **DOH** | Department of Highways |
| **DRR** | Department of Rural Roads |
| **DLT** | Department of Land Transport (licenses Phuket's bus and songthaew routes) |
| **MOTS** | Ministry of Tourism and Sports |
| **AOT** | Airports of Thailand |
| **OBEC, MHESI** | Office of the Basic Education Commission; Ministry of Higher Education, Science, Research and Innovation |
| **DOPA** | Department of Provincial Administration |
| **OSM** | OpenStreetMap, the open map of the world |

---

## 1. The Task

Phuket's residents make about 1.29 million trips a day, 99.4% of them by motorbike (61.5%) or car (37.9%); public
transport, taxis included, carries 0.6% (OTP<sup>2</sup>, Table 4.2-1: household survey of 1,200 households, February
2024). On top of the residents, Phuket had 14.2 million visitors in 2025: 3.5 million Thai and 10.7 million
foreign<sup>8</sup>. Route 402 is the island's backbone, and peak-hour speeds fall to 32.5 km/h on Chao
Fa / Suan Luang Road in town and 45.0 km/h on Route 402 near the Heroines Monument (OTP<sup>1</sup>, Table 6.3-121).

The study's question: **can an RL agent design a bus network that takes as many PCU as possible off congested
roads in the peak hour, with a fixed number of buses?** Phuket is the test case; the routes it produces are
indicative.

| | |
|---|---|
| **Area** | Phuket island: 716 traffic zones (H3 hexagons) [M: `data/zones.json`], 701 km of main roads<sup>11</sup> |
| **Design** | Up to 10 bus routes, each with a peak headway of 6, 8, 10, 12 or 15 min |
| **First three routes** | One per corridor family: east corridor (airport / Thalang – Route 402 – Chalong / Rawai), west coast (airport / Kamala – Patong – Kata / Rawai), east–west (Old Town / Chalong – Patong) |
| **Budget** | Peak buses: 150, 200, 250, 300 or 350, one run per budget. OTP's plan needs 191 buses in 2570–2575 (2027–2032) and 283 from 2576 (2033) (OTP<sup>2</sup>, Table 7.3-7) |
| **Bus** | 60-passenger low-floor EV bus (OTP<sup>2</sup>, s. 7.7), 2.1 PCU (DOH heavy bus), in mixed traffic |
| **Purpose** | Study RL as one method for determining bus routes; Phuket as a test case |
| **Objective** | Remove PCU from congested roads in the peak hour: each PCU removed is weighted by its road's congestion and summed as peak-hour delay saved against today's network (PCU-hours), after mode shift and traffic re-routing |
| **Not the objective** | Highest ridership, largest profit or best IRR, minimising total traffic delay or maximising throughput in the real network, or best service to passengers' needs (see below) |
| **Benchmark** | OTP's 10 proposed EV routes (OTP<sup>2</sup>, Tables 7.3-2 to 7.3-7), as reconstructed here |
| **Method** | RL only: GNN policy, masked PPO |

**What the objective does for the goals it doesn't target.** Ridership, delay, throughput and passengers' needs are
not optimised directly, but a network that removes many PCU from congested roads in the peak also works towards
them:
- **Congestion relief:** this is the objective itself, measured as delay saved on congested roads.
- **Ridership:** every PCU removed is a traveller, or a group of travellers, who switched to the bus. So removing
  more PCU means more riders, although the network with the most PCU removed is not necessarily the one with the most
  riders (a tourist leaving a taxi removes more PCU than a resident leaving a motorbike, section 4.4).
- **Traffic delay and throughput:** fewer vehicles on congested roads lower the delay of the traffic that remains and
  free road capacity, indirectly.
- **Passengers' needs:** a route only removes PCU if travellers choose it over their current mode, at their own
  values of time and costs. So the routes have to serve real trips reasonably well, indirectly and to a certain
  extent.

---

## 2. Literature Grounding

### 2.1 RL and optimisation for transit network design

Most RL work in this area solves the transit network design problem (TNDP): choose routes, and sometimes
frequencies, on a street or stop graph, to minimise passenger time and operator cost for a fixed demand. This
project uses the same kind of agent for a different objective: road congestion relief with elastic demand.

| Work | What it does | What we take from it, or how we differ |
|---|---|---|
| Holliday and Dudek (2025)<sup>26</sup> | A graph attention policy, trained with PPO, builds routes from shortest street paths (Laval, Canada: 632 nodes) | **Borrowed:** a graph policy with PPO, and route-by-route construction. Also a benchmark on Mandl (section 10.7). **Differs:** their objective is passenger and operator time for a fixed demand |
| Poudel and Li (2025)<sup>27</sup> | End-to-end RL with graph attention; each network is scored in a traffic simulator where buses run in traffic (Bloomington, Indiana) | **Borrowed:** buses scored in mixed traffic, and frequencies driven by capacity: an overloaded route gets a shorter headway while the budget allows. **Differs:** its transit demand is fixed; ours comes from a mode-choice model |
| Darwish, Khalil and Badawi (2020)<sup>28</sup> | Attention-based deep RL for routes and frequencies on Mandl (15 nodes); later found not to scale | **Borrowed:** the Mandl benchmark as a check on the agent. **Lesson:** keep the action space small, hence a 337-node candidate graph, not the 2,079-node road graph [M] |
| Yoo, Lee and Han (2023)<sup>29</sup> | Q-learning with route expansion as the action; the number of lines is chosen too | **Borrowed:** a STOP action, so the agent decides how many routes to build |
| Wei et al. (2020)<sup>30</sup> | Actor-critic metro expansion, station by station, under a construction budget (Xi'an) | **Borrowed:** the budget as a hard constraint enforced by action masks, with separate runs per budget |
| Cipriani, Gori and Petrelli (2012)<sup>31</sup> | A genetic algorithm for bus network design, with modal split, transit assignment and car user equilibrium in the loop (Rome) | **Borrowed:** the evaluator structure (mode choice, then car re-assignment, then congestion). **Differs:** we replace the genetic algorithm with RL (section 7) |
| Schulman et al. (2017)<sup>32</sup> | Proximal policy optimisation (PPO) | **Borrowed:** the training algorithm |
| Mandl (1980)<sup>33</sup>; Mumford (2013)<sup>34</sup>; Ahmed, Mumford and Kheiri (2019)<sup>35</sup>; Nayeem, Rahman and Rahman (2014)<sup>36</sup> | The Mandl benchmark network and published 6-route solutions | **Borrowed:** our Mandl evaluator reproduces their published values exactly (section 10.7) |

### 2.2 Transport modelling methods borrowed

| Method | Source | Where it is used |
|---|---|---|
| Four-step demand model, gravity distribution with balancing, feedback | Ortúzar and Willumsen (2011)<sup>24</sup> | Demand (section 4.1) |
| Gravity impedance of Phuket residents, by purpose | OTP<sup>1</sup>, Table 6.3-113 | Trip distribution (shape kept; one scale fitted) |
| Binary logit mode choice with time and fare coefficients for residents, Thai and foreign tourists | Siridhara and Wongchavalitkul (2018)<sup>4</sup>, Table 5-1 | Bus against each own mode (section 4.4) |
| BPR link delay function | Bureau of Public Roads (1964)<sup>19</sup> | Link times and the reward's congestion weighting |
| User equilibrium; Frank-Wolfe algorithm | Wardrop (1952)<sup>20</sup>; Frank and Wolfe (1956)<sup>21</sup> | Car re-assignment after mode shift |
| Signal delay at a fixed cycle | Webster (1958)<sup>22</sup> | Junction capacity and delay |
| Path-based OD matrix estimation | Spiess (1990)<sup>23</sup> | Fit of the OD matrix to counts |
| GEH statistic | Highways England (2020)<sup>25</sup> | Fit to counts |

### 2.3 From the literature to our settings

| Setting | Our choice | Why (grounding) |
|---|---|---|
| Policy | Graph message passing over the candidate graph, 3 rounds | Holliday and Dudek<sup>26</sup>: graph policies fit route construction on networks of any size |
| Algorithm | PPO with action masks | Holliday and Dudek<sup>26</sup>; Schulman et al.<sup>32</sup>: stable on-policy updates; masks keep every action legal |
| Action space | Next node on a 337-node candidate graph; END; STOP; headway | Darwish et al.<sup>28</sup> didn't scale on the full graph; a candidate graph keeps the action count small |
| Frequencies | Headway chosen per route in the episode, plus capacity-driven shortening | Our choice, with the capacity rule of Poudel and Li<sup>27</sup> |
| Number of routes | Agent may STOP after 3 routes; at most 10 | A STOP action as in Yoo et al.<sup>29</sup>. The limit of 10 is a setting of this study, not a target: any number can be set, and more than 10 hasn't been tried yet. It happens to equal the number of OTP's routes |
| Constraint | Fleet budget enforced by masks; separate runs per budget | Wei et al.<sup>30</sup> (budget masks) |
| Evaluator | Mode choice + car user equilibrium + BPR congestion | Cipriani et al.<sup>31</sup> (structure) |
| Reward | Peak-hour PCU delay saved, after re-assignment | Our objective. None of the RL works above reward relief of mixed-traffic congestion |
| Validation | Mandl benchmark with the standard objective | Darwish et al.<sup>28</sup> and Holliday and Dudek<sup>26</sup> report on Mandl, so the agent can be compared |

**Conclusion:** the agent follows the established construction approach: a graph policy with PPO, built node by
node with masks, as in Holliday and Dudek and Yoo et al. It adds joint headway choice and capacity-driven
frequencies. What's new here is the objective: the reward is the congestion a bus network removes from mixed traffic,
measured through mode choice and re-assignment. The evaluator's structure follows Cipriani et al., with RL in place of
their genetic algorithm.

---

## 3. Data Sources

All data are secondary (published counts, surveys, reports and open data); no new surveys were made. The partial
calibration uses Phuket data only. Files are in `data/raw/` unless noted.

| Data | Year | Used for | Source | Access |
|---|---|---|---|---|
| Roads, traffic signals, places, municipal boundary, coastline | 2026 | Road network, junctions, trip generators | OpenStreetMap contributors<sup>11</sup> | ODbL 1.0 |
| Population on 400 m H3 hexagons (`population.csv`) | 2023 | Spatial pattern of residents | Kontur<sup>10</sup> | CC BY 4.0 |
| 7,242 trip-generating places (`places.csv`): hotels (rooms), schools, universities, hospitals, attractions, piers, airport, shops | 2025–26 | Trip-ends per zone | Public registers (tourism, education, health, marine and provincial agencies), AOT<sup>9</sup>, OSM<sup>11</sup>; each row of the file names its source | Public registers |
| Station traffic counts (AADT) by vehicle class (`doh_aadt_2568_phuket.csv`) | 2025 | Partial calibration: class factors, OD correction | DOH<sup>5</sup> | Open data |
| DOH counts at Phuket stations, 2017–2025 (`doh_aadt_phuket_2560_2568.csv`) | 2017–25 | Growth factor for the 2017 counts of Siridhara and Wongchavalitkul<sup>4</sup> (× 0.68) | DOH<sup>6</sup>, via `tools/doh_series.py` | Open data |
| Rural road counts | 2026 | OD estimation (low weight), check | DRR<sup>7</sup> | Open data |
| Peak-hour town counts, 9 points | 2017 | OD estimation, check | Siridhara and Wongchavalitkul<sup>4</sup>, Ch. 4 | Report |
| Camera counts at 21 points (`otp_2567_midblock_phuket.csv`) | 2024 | Checks: peak-hour share, level of the DOH counts | OTP<sup>1</sup>, Table 5.7-9 | Report |
| Household survey: person trips by purpose, mode shares, gravity impedance, trip length, floating-car speeds | 2024 | Resident demand; trip-length and speed fit | OTP<sup>2</sup>, Table 4.2-1; OTP<sup>1</sup>, Ch. 6 | Report |
| Visitor survey mode shares (`otp_2567_phuket_visitor_modes.csv`) | 2024 | Tourist modes | OTP<sup>2</sup>, s. 4.2.1.3 | Report |
| Visitors by nationality, length of stay (`mots_2568_phuket_visitors.csv`) | 2025 | Thai and foreign tourist split | MOTS<sup>8</sup> | Open data |
| OTP's 10 proposed EV bus routes, headways, fleet, ridership cases (`otp_2567_*`) | 2024 (cases for 2037) | Benchmark; new-service scales (fitted to OTP's forecasts) | OTP<sup>2</sup>, Tables 5.2-3, 5.2-4, 7.3-2 to 7.3-7 | Report |
| Mode-choice coefficients | 2018 | Mode choice | Siridhara and Wongchavalitkul<sup>4</sup>, Table 5-1 | Report |
| 19 DLT routes in service: km, headway, fleet (`existing_2567_route_waypoints.json`) | 2024 | Today's network: the reference that delay saved is measured against | OTP<sup>2</sup>, Table 4.1-1 (DLT data) | Report |
| Stops and shapes of the routes in service | 2026 | Tracing today's routes | phuketbus.cloud<sup>14</sup> | Website |
| LRT phase 1 (Airport – Chalong): stations, 230 passengers per tram, 24 trams, fare (`lrt_phuket_phase1.json`) | 2014 study | Separating OTP's bus and LRT ridership | OTP<sup>3</sup>, Table 2.2.4-2 | Report |
| Elevation tiles (SRTM-based) | – | Hill and curve slowdowns | Mapzen / AWS Terrain Tiles<sup>12</sup> | Open data |
| Fuel prices, fuel economy, km per year; rental, taxi and ride-hailing fares | 2015–26 | Perceived private costs in mode choice | Daily fuel price report<sup>16</sup>; fuel economy<sup>17</sup>; km per year (assumed); rental, taxi and ride-hailing fare guides (2025–26) | Public |
| PCU equivalents by vehicle class | – | Vehicles to PCU | Department of Highways PCU equivalents | Table |
| Vehicle occupancy (persons per vehicle) | 2016 | Persons to vehicles | Vans: GIZ<sup>15</sup>; cars, motorbikes and taxis assumed | Report |
| Mandl network and demand (`mandl/`) | 1980 | Benchmark of the agent | Mandl<sup>33</sup>, via Ahern, Paz and Corry<sup>18</sup> | CC BY |

---

## 4. Traffic Simulation

### 4.1 How the demand is built

The model hour is the weekday morning peak.

| Step | Method | Main inputs |
|---|---|---|
| Zones | 716 H3 hexagons (about 0.74 km²) [M]; trip-ends = Σ place value × factor, for example hotel rooms × 0.7 occupancy × 1.9 guests × 2.5 trip-ends a day (assumed factors); homes = 2 × population (assumed) | `places.csv` (source per row), Kontur<sup>10</sup> |
| Residents | 1.29 M person trips a day by purpose: home–work 37.1%, home–education 2.3%, home–other 48.5%, non-home 12.2%. Doubly constrained gravity model with OTP's Phuket impedance c^X1 · exp(X2 c) per purpose | OTP<sup>1</sup>, Tables 6.3-110, 6.3-113 |
| Resident segments | Car available 36.7%, motorbike only 58.3%, no vehicle 5% (assumed), solved so the modes match the survey: motorbike 61.5%, car 37.9%, public transport 0.6% | OTP<sup>2</sup>, Table 4.2-1 |
| Tourists | Hotel trip-ends to attractions, food and shops, exp(−β t), β fitted (section 4.5); 89.8% foreign, 10.2% Thai by tourist-days | MOTS<sup>8</sup> |
| Hub trips | Airport, piers and bus terminal to hotels (80%) and homes (20%) (assumed split) | Passengers: AOT<sup>9</sup>, marine passenger data (in `places.csv`) |
| Modes | Base-year shares per segment; walk share falls with distance; vehicles = persons / occupancy × deadhead × class factor | Tourists: OTP<sup>2</sup>, s. 4.2.1.3; van occupancy<sup>15</sup>; other occupancies, hub shares and deadhead assumed |
| PCU | DOH equivalents: car 1.0, motorbike 0.333, EV bus 2.1, songthaew 1.5; truck 2.354 (Phuket truck mix) | Department of Highways; truck mix: DOH<sup>5</sup> |
| Peak hour | 0.087 × daily PCU OD (surveyed peak hour / daily traffic at 11 DOH stations) | OTP<sup>1</sup>, Table 6.3-119 |

### 4.2 Network and assignment

| Item | Setting |
|---|---|
| Roads | OSM trunk to unclassified roads<sup>11</sup>: 2,079 nodes, 3,914 directed links, 701 km [M]; lanes, capacity and free-flow speed by road class (assumed defaults) |
| Dense areas | Town centres (Phuket Town, Patong, Kata–Karon, Chalong ...): speed × 0.65, capacity × 0.90, fitted to floating-car speeds (OTP<sup>1</sup>, Table 6.3-121; section 4.5) |
| Terrain | Grade and curvature from elevation tiles<sup>12</sup> reduce speed (hill roads to Patong and Kamala: × 0.45–0.7) [M] |
| Signals | 146 OSM signal nodes merged into 78 junctions<sup>11</sup>; approach capacity × 0.55 (assumed green share), plus 0.3 min delay (Webster's formula<sup>22</sup> at an assumed 120 s cycle) |
| Link time | BPR: t = t0 (1 + 0.15 (V/C)^4)<sup>19</sup> |
| Assignment | Frank-Wolfe user equilibrium<sup>20,21</sup>, 25 iterations for the base year; distribution fed back twice on equilibrium times<sup>24</sup>. When a bus network takes travellers off the road, the remaining traffic is assigned again, so drivers move to roads that became less congested |

### 4.3 The bus evaluator (full model, `sim/bus.py`)

For a set of routes, the evaluator does the following. Distances, times and penalties without a citation are this
project's assumptions.

1. **Stops:** a stop at every popular place within 250 m of the route, merged and filled to keep spacing at
   200–600 m.
2. **Bus run time:** congested link time × 1.1 (at least the time at 50 km/h), plus 25 s per stop.
3. **Transit generalised time:** walking (up to 800 m), half the headway as wait, ride time, and transfers
   (+7.5 min each).
4. **Mode shift:** a binary logit of the bus against each own mode (section 4.4).
5. **Capacity limit:** each stretch of route holds at most 60 passengers (OTP<sup>2</sup>, s. 7.7) × buses an hour.
   An OD pair keeps the share of its riders that fits on the fullest stretch of its path; the rest stay in their own
   mode, and their vehicles stay on the road.
6. **Traffic:** removed vehicles leave the peak OD, buses are added as fixed link loads, and Frank-Wolfe
   re-assignment runs to a relative gap of 1e-4.
7. **Outputs:** riders carried and demanded, boardings, fleet, bus-km, PCU trips and PCU-km removed, and peak delay.

### 4.4 From a traveller's choice to PCU removed

The reward never counts riders directly. It counts the delay saved by the vehicles that leave the road, and how many
vehicles leave is decided by the travellers' mode-choice model. This model therefore acts as a **hidden part of the
reward function**: it decides which routes are worth building, although it doesn't appear in the reward formula.

**The choice.** For every OD pair and traveller segment, the bus competes with each of the segment's own modes m
(car, motorbike, rental car or motorbike, taxi, ride-hailing, van) in a binary logit:

    U_bus = ASC_g + b_time,g × GT_bus + b_fare,g × fare
    U_m   = b_time,g × t_road + b_fare,g × cost_m(km_road)
    P(bus | m) = 1 / (1 + exp(U_m − U_bus))

where GT_bus is the bus's generalised time (walk, half the headway as wait, ride and transfer penalties, section 4.3),
t_road and km_road are the car time and distance on the congested road network, and cost_m is the perceived cost of
mode m per traveller. The time and fare coefficients are taken as published by Siridhara and Wongchavalitkul
(2018)<sup>4</sup>, Table 5-1, for Phuket:

| Group g | b_time (per min) | b_fare (per baht) | Implied value of time |
|---|---|---|---|
| Residents | −0.0254 | −0.2394 | about 6 baht per hour |
| Thai tourists | −0.01867 | −0.0379 | about 30 baht per hour |
| Foreign tourists and hub trips | −0.0689 | −0.0362 | about 114 baht per hour |

The perceived costs are: residents' own car and motorbike, fuel only (fuel price<sup>16</sup>, fuel economy<sup>17</sup>);
tourists' rental car and motorbike, the daily rental spread over the km a vehicle runs in a day (assumed), plus
fuel; taxis and ride-hailing, the market fare (2025–26 fare guides); vans, the shared-van fare. All vehicle costs are
shared among the vehicle's occupants. The constants ASC_g are calibrated so that today's network carries today's
ridership, and a new scheduled EV route gets a further constant fitted to OTP's ridership forecasts (section 4.5).

**From riders to PCU.** The riders gained from each own mode m leave that mode, and their vehicles leave the road:

    PCU removed (peak) = Σ over segments and own modes of
        trips_m × (P_bus,new − P_bus,today) ÷ occupancy_m × deadhead_m × class factor_m × PCU_m × 0.087

| Own mode | Occupancy (persons per vehicle) | Deadhead | PCU |
|---|---|---|---|
| Car (own or rental) | 1.5 (assumed) | 1.0 | 1.0 |
| Motorbike | 1.2 (assumed) | 1.15 | 0.333 |
| Taxi, ride-hailing | 1.8 (assumed) | 1.3 | 1.0 |
| Van | 5.2<sup>15</sup> | 1.3 | 1.0 |

The class factors (car and taxi 0.72, van 1.97, motorbike 0.43 [M: `data/base_params.json`]) are fitted to the DOH
counts (section 4.5), and 0.087 is the peak-hour share.

**What this means for the agent.** How many PCU a route removes depends on:
- **its service:** walk, wait (half the headway), ride time and transfers, all inside GT_bus;
- **the fare:** 15 baht flat here (OTP's cases use 30 baht or free);
- **who travels on it:** foreign tourists value time about 19 times as much as residents, so a fast route attracts
  them most;
- **what they leave:** a tourist leaving a taxi (about 0.72 PCU per traveller after occupancy and deadhead) removes
  more than twice the PCU of a resident leaving a motorbike (about 0.32 PCU), and taxi users, who pay most, switch
  most;
- **where the vehicles were:** the delay saved then weights each PCU by its road's congestion (section 6).

So the agent is rewarded most for fast, frequent routes that carry tourists out of taxis and rental vehicles, and
commuters out of cars, on congested roads.

### 4.5 Partial desktop calibration

The model is **partly calibrated, as a desktop exercise**: a small number of island-wide parameters are fitted to
published Phuket data: counts at 51 points (23 DOH, 19 DRR, and 9 counted by Siridhara and Wongchavalitkul<sup>4</sup>),
speeds on 3 roads, a mean trip length and a ridership estimate. No new surveys were made. The model is **not**
calibrated pair by pair, class by class or traveller type by traveller type against observed travel. What is fitted,
and to what:

| What is fitted | Fitted to | Result |
|---|---|---|
| Residents' cost scale (one value for all purposes) | Mean vehicle trip 10.54 km (OTP<sup>1</sup>, Table 6.3-116) | Model 10.04 km [M] |
| Tourist distance decay β (one value) | Spread of errors at the DOH counts<sup>5</sup> | β = 0.12 per minute, weakly identified [M: `data/calibration.json`] |
| Vehicle-class factors (one per class, for all traveller types together) | DOH daily counts by class at 23 points<sup>5</sup> | [M: `data/base_params.json`] |
| OD correction factors (only on OD pairs whose paths cross a count point; kept within 0.33–3× of the model's own pattern) | DOH<sup>5</sup>, DRR<sup>7</sup> and 2017 town counts<sup>4</sup> at 51 points | DOH R² 0.84, model / observed 0.94; 2017 town counts, peak R² 0.85; DRR R² 0.67 [M: `data/odme.json`] |
| Town speed and capacity factors (one pair for all dense areas) | OTP floating-car speeds on 3 roads (OTP<sup>1</sup>, Table 6.3-121) | Chao Fa 33.4 against 32.5 km/h observed; the other two 10–19% slow [M: `data/speeds_fit.json`] |
| Bus constants on today's service | An estimate of 9,700 fixed-route riders a day: DLT fleets (OTP<sup>2</sup>, Table 4.1-1) × 45.75 passengers per vehicle a day (Siridhara and Wongchavalitkul<sup>4</sup>, Table 4.5.1-1); not counted boardings | Today's network: 9,348 riders carried [M: `data/bus_existing.json`] |
| New scheduled service: scales B_E (EV routes) and B_L (LRT) on each group's time coefficient | OTP's model forecasts for 2580 (2037), not observed ridership: the LRT alone adds 75,651 trips a day (case 2 − case 1); OTP routes + LRT at 30 baht carry 133,235 (case 3) (OTP<sup>2</sup>, Tables 5.2-3, 5.2-4) | B_E = 99.15, B_L = 267.04 [M: `data/new_service.json`] |

What is **not** calibrated against observations:

| Part of the model | Where it comes from instead |
|---|---|
| The OD pattern of most pairs | The gravity model on proxy trip-ends (places, population). Pairs that cross no count point keep it unchanged, and 27% of the corrected pairs end at the 0.33 / 3 bound [M: `data/odme.json`] |
| Trips by traveller type (residents, Thai and foreign tourists, hub trips) | Survey totals and assumed splits; the counts see vehicles, not who is in them |
| Mode shares by traveller type | OTP's household and visitor surveys (OTP<sup>2</sup>, Table 4.2-1, s. 4.2.1.3; the visitor survey has 400 respondents and no nationality split); hub shares and the car / motorbike split of rentals are assumed |
| Occupancies and deadhead | Van occupancy from GIZ<sup>15</sup>; the rest assumed |
| Mode-choice coefficients | Siridhara and Wongchavalitkul<sup>4</sup>, Table 5-1, used as published (not re-estimated) |
| Trucks | An assumed OD; the fitted truck factor is very low, so the truck pattern is poorly represented |
| Time of day | One peak-hour share (0.087; OTP<sup>1</sup>, Table 6.3-119) for every link and class; weekday morning only |
| Independent validation | None held out. OTP's 2024 camera counts (OTP<sup>1</sup>, Table 5.7-9) are used as checks only, because their exact locations aren't published |

B_E and B_L are scale factors: a new EV route's constant is the constant fitted to today's service + B_E ×
|b_time| of the group. They are not travel times. They are fitted to OTP's demand forecasts without the capacity
limit, because OTP's cases are demand forecasts.

### 4.6 The fast evaluator (`sim/fast.py`)

A full evaluation takes about 15 s [M], too slow for tens of thousands of training evaluations. The fast evaluator
approximates it with the same parameters:

- transit time with at most one transfer, at shared candidate nodes;
- the same mode choice and capacity limit;
- PCU changes loaded on the base-year paths, with exact BPR delay on those paths but no re-routing.

It is compiled with numba. In training, every network is scored by the fast evaluator. Final designs are re-scored
by the full model. On the trained networks the two correlate at r = 0.88 [M], and the full model is usually
10–30 PCU-h higher.

---

## 5. Problem Formulation

The design is a finite-horizon MDP. One episode builds one network.

| | |
|---|---|
| **State** | Static node features: position, trip-ends and resident / tourist demand within 800 m, congestion weight of the roads at the node, dense-area flag. Dynamic features: on the current route, current node, on earlier routes (count), in the corridor family's start / end area. Global: route index, phase (start / extend / headway), km so far, fleet / budget. Edge features: km, free-flow minutes, marginal delay per PCU |
| **Actions** | One discrete space: 337 node actions (start node, or next node) + END (finish the route) + STOP (finish the network) + 5 headways (6, 8, 10, 12, 15 min) |
| **Masks** | No node twice in a route; route 8–60 km one way; at most 50% of a route's edges on earlier routes; routes 1–3 start and end in their corridor family's areas; headways that would exceed the fleet budget are masked; if none fits, only STOP is allowed and the route is dropped. **Route shape:** directness, loops, branches and repeated road (section 11.1) |
| **Transition** | Deterministic: the network grows by a node, or a route is finished and the network is re-evaluated |
| **Capacity step** | After each route, any route above capacity gets the next shorter headway while the budget allows (up to 4 rounds) |
| **Episode end** | 10 routes, or STOP after route 3 |
| **Return** | The final network's value: delay saved against today's network, minus 1 for each dropped route |

| Phase | Legal actions |
|---|---|
| start | A start node (family area for routes 1–3); STOP from route 4 |
| extend | A neighbouring node that passes the masks; END once the route is at least 8 km and, for routes 1–3, in the end area |
| headway | A headway that fits the fleet budget; STOP if none does |

---

## 6. Reward Design

| Term | Value | Purpose |
|---|---|---|
| Route finished | Increase in the network's delay saved (fast evaluator, PCU-h, peak hour) | Shaped reward: credit for each route when it is added |
| Route given up | −1 | Discourages routes that can't be finished (below) |
| Loops and branches over the limit (penalty runs only) | −P PCU-h each, P = 2 or 5 | Discourages loops and spurs without forbidding them (section 11.1) |
| Fleet | Hard budget (masks), not a reward term | Operating cost as a constraint |

The rewards over an episode add up to the training **return**: the final network's value, minus 1 for each route
given up, minus any shape penalty. The network's **value** itself has neither.

**How delay saved is computed.** Delay saved is the change in total peak-hour delay over every road link, between
today's network and the new one:

    delay       = Σ over links of  x × (t(x) − t0)   (+ fixed signal delay × x)
    delay saved = delay(today's network) − delay(new network)

where x is the link's PCU in the peak hour, t(x) its congested travel time from the BPR curve<sup>19</sup> and t0 its
travel time on an empty road. No explicit weight is applied to each PCU removed. The weighting comes from the BPR
curve: delay rises with the fourth power of V/C, so removing 100 PCU from a jammed road cuts total delay far more
than removing 100 PCU from a quiet one (table below). The result also includes:
- **the buses' own PCU** (2.1 per EV bus) on the roads they use;
- **re-routing**, in the full model: traffic that moves onto a road freed by the bus.

The full model (used for every reported result) re-assigns traffic with Frank-Wolfe after mode choice. The fast
evaluator (used in training) keeps traffic on its base-year paths and computes the BPR delay on each link at the new
flow.

**Weighted and straight-sum views.** Every delay-saved figure in this README is the **weighted** view: each PCU
removed counts by the congestion of its road. Two **straight sums** are reported alongside, and not rewarded:
- **PCU trips removed:** the PCU of vehicles that leave the road in the peak hour, counted equally wherever they
  are;
- **net PCU-km removed:** PCU × km taken off the road, minus the buses' own PCU-km, with no regard to congestion.

**Routes given up.** A route the agent starts but can't finish is dropped, in two cases:
1. **dead end:** every way forward is masked while the route is still shorter than the 8 km minimum;
2. **over budget:** the route is complete, but every headway from 6 to 15 minutes would need more buses than the
   budget has left.

The network stays as it was, the dropped route still uses one of the 10 route slots, and the reward is −1. Without
it, giving up would cost nothing, and the agent would learn too slowly to avoid dead ends and budget overruns. One
point is small next to a route's value (median 16.8 PCU-h per route in the best networks [M]).

**Why delay saved: the implicit weights.** Taking one PCU off link l saves its marginal delay. With the BPR
curve<sup>19</sup> that is t0 × 0.75 × (V/C)^4 on top of its own time t0. So the weight grows steeply with
congestion:

| V/C of the link | Weight on top of t0 (× t0) | Relative to V/C 0.5 |
|---|---|---|
| 0.5 | 0.047 | 1 |
| 0.8 | 0.31 | 6.6 |
| 1.0 | 0.75 | 16 |
| 1.2 | 1.56 | 33 |

A PCU removed from a jammed road is worth about 33 times one removed from a free-flowing road. Buses add their own
PCU to the roads they use, so a route on a jammed road has to remove more traffic than its own buses add to score.
How many PCU a route removes in the first place is decided by the mode-choice model (section 4.4).

**Why operating cost is a constraint, not a reward term.** Pricing it would need a rate between baht and PCU-hours.
A rough estimate made for this project put one bus at about 10 peak PCU-hours a day. At that rate every network,
OTP's included, would score below zero, and the ranking would depend on an uncertain rate. Maximising delay saved for
a given fleet is the same problem with the rate set implicitly. Runs at five budgets then trace delay saved against
fleet size.

**Capacity in the reward.** Only carried riders count. Riders who don't fit stay in their own mode, so their
vehicles stay on the road. This closed a loophole: in an earlier version, over-capacity routes were credited for riders
they couldn't carry (section 11.1).

---

## 7. Why Reinforcement Learning

The project uses RL only. This section explains why RL is a sound choice for this problem, and what it costs.

| Consideration | RL (construction policy) | Genetic algorithm / metaheuristics | Mathematical programming (MILP, bi-level) |
|---|---|---|---|
| **Hard constraints** (budget, route length, overlap, corridor families) | Enforced exactly at every step by action masks; no infeasible network is ever evaluated | Crossover and mutation create infeasible networks that need repair or penalty terms | Exact, but needs a linear or convex model |
| **Evaluator** (logit mode choice + user equilibrium + BPR) | Used as a black box | Used as a black box | Non-convex bi-level problem; needs heavy simplification for an exact solver |
| **Credit assignment** | Shaped reward per route shows which route added what | Fitness of the whole network only | – |
| **Search** | Policy learns where good routes go (congested corridors, demand) and samples there | Population search, no learned model of the problem | Exact within the simplified model |
| **Reuse** | The trained policy can be resumed or fine-tuned for a new budget, demand year or fare (`--resume`) | Starts from scratch for every new scenario | Re-solve per scenario |
| **Literature on Mandl** (ATT, min) | This agent: 10.39 [M]; neural evolutionary 10.37<sup>26</sup> | Best published 10.12–10.27<sup>34,35,36</sup> | Small instances only |
| **Evaluation budget** | About 40,000 fast evaluations per run (4,000 episodes × about 10 routes) [M] | Usually thousands to tens of thousands | – |

Why RL here:

1. **The task is sequential.** A network is built route by route and node by node, and each choice changes what
   the next one is worth: overlap, transfers, budget left. That is a sequential decision problem, which is what RL
   solves.
2. **Constraints are easy to keep exact.** Masks keep every network within budget and within the route rules. A
   genetic algorithm would need repair operators, and those repairs bias the search.
3. **The evaluator stays realistic.** Because RL only needs a reward, the mode choice, capacity limit and
   re-assignment stay in full. A mathematical program would need them linearised.
4. **A learned policy carries knowledge.** The GNN reads congestion and demand on the graph. A trained policy can be
   resumed for new scenarios, while a genetic algorithm's population has to be rebuilt.
5. **It's established for this problem class.** Holliday and Dudek<sup>26</sup>, Yoo et al.<sup>29</sup> and Poudel
   and Li<sup>27</sup> use RL for transit design. On Mandl, our agent reaches the level of a neural evolutionary
   algorithm (section 10.7).

What RL doesn't give: metaheuristics still hold the best Mandl results, by 0.2–0.3 minutes. There's no optimality
guarantee. Results vary by seed (section 10), and training can collapse under strict constraints (section 12). A
genetic algorithm run on the same evaluator would be the natural comparison; it's outside this project's RL-only
scope.

---

## 8. Algorithm and Training Configuration

| Setting | Value |
|---|---|
| Algorithm | PPO, clipped objective (ε = 0.2), action masks |
| Policy | 3 rounds of message passing over the candidate graph (hidden size 64, residual updates, edge features), heads for nodes, END / STOP, headways and value |
| Advantage | GAE, γ = 1, λ = 0.95 (episodic, undiscounted) |
| Batch | 16 episodes, 4 epochs per batch |
| Loss | −clipped surrogate + 0.5 × value loss − 0.02 × entropy |
| Optimiser | Adam, learning rate 3 × 10⁻⁴, gradient norm clip 0.5 |
| Episodes | 4,000 per run |
| Budgets | 150, 200, 250, 300, 350 buses |
| Route shape | None (first runs); then three versions of the rules (section 11.1), with loops and branches as a mask (`--shape=mask`) or a penalty (`--shape=penalty --penalty=2` or `5`) |
| Seeds | 1 and 2 for every configuration (3 for the second-version rules); collapsed runs replaced by new seeds |
| Saved per run | `best.json` (highest-return network found), `greedy.json` (greedy policy after training), `policy.pt`, `ckpt.pt` (optimizer and RNG, for exact resume), `log.csv`, `episodes.csv` (every episode, without penalty) |
| Device | CPU, or GPU for the policy and updates (`--device=cuda`); the evaluator always runs on the CPU |

**Training runs.** All training was done on two consumer-grade computers with NVIDIA RTX GPUs. The runs covered the
five bus budgets, two or three seeds each, three ways of handling loops and branches (mask, penalty 2, penalty 5) and
the successive versions of the route-shape rules. A run of 4,000 episodes takes about 2–3 hours on a GPU, and up to
10 runs share one GPU (about 1.5 GB of video memory each). Even with the same seed, the two computers can produce
different networks, because GPU arithmetic is not bit-for-bit reproducible across hardware.

---

## 9. Evaluation Method

| Step | What |
|---|---|
| Best and greedy | For each run: the best network found during training, and the network the trained policy builds greedily |
| Full model | Both re-scored by `sim/bus.py` (mode choice, capacity limit, Frank-Wolfe re-assignment) with `tools/rl_full_check.py` |
| Budget check | Fleet recounted from cycle times; every network must be within its budget |
| Views | Weighted: delay saved (PCU-h). Straight sum: PCU trips removed and net PCU-km removed (peak hour) |
| Benchmark | The same evaluator on OTP's 10 routes (175 buses, every 10 min) |
| Seeds | Two or three seeds per configuration; the mean and every value are reported |
| Agent check | The same policy and PPO settings on Mandl's benchmark, against published solutions |
| Constraint check | `tools/shape_check.py`: fleet, loops, branches, directness and repeated road recomputed from every logged episode and every saved network, independently of the environment's counters |
| Collapse stop | A run whose last 200 episodes average under 20% of the budget after 600 episodes stops itself and is replaced with a new seed |

---

## 10. Results and Evaluation

All results in this section are scores **inside the traffic model**, which is only partly fitted to published data
(section 4.5) and not calibrated against real traffic. They compare networks under the model's assumptions; they
don't predict real-world congestion relief. The RL routes are indicative outputs of a method study, not proposals.

Every delay-saved figure is the **weighted** view: peak-hour PCU-h saved, with each PCU counted by its road's
congestion (section 6). PCU trips and net PCU-km removed are the straight sums. All figures are from the full model
with the capacity limit, at a 15-baht flat fare, for the best network of each run after 4,000 episodes.

### 10.1 Benchmark: OTP's 10 routes

**How the benchmark was built.** None of the figures below are published by OTP or DLT. They are this project's
reconstruction, scored in this project's model:

| What | How we derived it | What may differ from the source |
|---|---|---|
| OTP's 10 route alignments | Traced onto OpenStreetMap roads from the route descriptions and maps of the Phuket volume (OTP<sup>2</sup>, Appendix D, Figure 7.3-4) | Exact roads, turns and the return direction where the report doesn't show them |
| OTP's stops | Our stop rule (popular places, spacing), not OTP's 775 stops (OTP<sup>2</sup>, Table 7.3-4) | Stop locations and spacing |
| OTP's headways | 10 minutes on every route, OTP's plan from 2576 (OTP<sup>2</sup>, Table 7.3-2) | OTP's own timetable by route and period |
| OTP's fleet | Our cycle-time count: 175 buses, against OTP's 191 (2570–2575) and 283 (from 2576) (OTP<sup>2</sup>, Table 7.3-7) | Run times, layover and reserve |
| Ridership, PCU removed, delay saved | Our model's mode choice and traffic assignment | Everything that depends on our demand model, vehicle classes and occupancies |
| Breakdown of vehicles and traffic | Vehicle classes, occupancies, PCU factors and the peak-hour share are partly assumed or taken from other studies (sections 4.1, 4.5) | The real class mix of traffic on each road |

**OTP's routes without the LRT, at 15 baht, are derived by us.** OTP's report has no such case: its ridership cases
always include the planned LRT, and its bus fares are either 30 baht or free (OTP<sup>2</sup>, Tables 5.2-3, 5.2-4). We
derived the case in three steps:
1. **The LRT on its own:** the difference between OTP's case with the LRT only and its do-nothing case (75,651 trips a
   day) is used to fit the LRT's constant, B_L;
2. **The bus routes:** OTP's case with its EV routes and the LRT at 30 baht (133,235 trips a day) is then matched by
   fitting the EV routes' constant, B_E, with the LRT's effect already accounted for;
3. **15 baht, no LRT:** OTP's routes are scored with these constants, without the LRT, at the 15-baht fare used for
   every network in this study.

Where the sources gave no value, we used the value we judged most appropriate. Those choices may not match OTP's,
and parts of the reports or data may have been misread. So these figures describe OTP's network as reconstructed
here, not as OTP would evaluate it.

Changes are against today's network (19 DLT routes, 73 buses, 1,017.3 PCU-h of peak delay [M]). Source [M]:
`data/bus_otp_no_lrt.json`, `bus_otp_no_lrt_30baht.json` (`tools/otp_fare_check.py`), `bus_otp.json`.

| Network | Routes | Buses | Delay saved (PCU-h) | PCU trips removed (peak) | Net PCU-km removed (peak) | Riders carried / day | Demand / day |
|---|---|---|---|---|---|---|---|
| **OTP, no LRT, 15 baht** | 10 | **175** | **128.4** | 2,915 | 25,989 | 114,117 | 148,442 |
| OTP, no LRT, 30 baht | 10 | 175 | 88.6 | 2,216 | 18,583 | 80,626 | 103,403 |
| OTP + LRT, 15 baht | 10 + LRT | 175 + LRT | 135.3 | 3,529 | 27,108 | 150,044 | 219,170 |

The first row is the benchmark used everywhere below.

### 10.2 Without route-shape rules

The first runs had no rule on route shape. Source [M]: `data/rl_full_check_norules.json`.

| Budget | Seed 1: routes | Seed 1: buses | Seed 1: delay saved | Seed 1: PCU trips | Seed 1: net PCU-km | Seed 2: routes | Seed 2: buses | Seed 2: delay saved | Seed 2: PCU trips | Seed 2: net PCU-km | **Mean delay saved** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 150 | 5 | 150 | 84.2 | 1,964 | 20,417 | 4 | 145 | 95.3 | 2,199 | 21,750 | **89.8** |
| 200 | 6 | 199 | 90.3 | 2,326 | 22,127 | 5 | 197 | 112.8 | 2,489 | 25,256 | **101.6** |
| 250 | 7 | 242 | 117.5 | 2,510 | 24,291 | 7 | 248 | 132.3 | 2,907 | 27,528 | **124.9** |
| 300 | 9 | 299 | 134.4 | 3,160 | 29,464 | 8 | 299 | 141.2 | 3,473 | 33,096 | **137.8** |
| 350 | 8 | 346 | 156.9 | 3,490 | 34,144 | 10 | 343 | 159.0 | 3,469 | 36,154 | **158.0** |

These scores are high, but the routes zigzag, loop back on themselves and branch off to single places and back
(median directness up to 2.63, one route 29.6 times the direct distance between its ends [M]). Section 11.1 explains
why the agent did this and how the rules were added.

### 10.3 First version of the route-shape rules

Fresh runs with a directness limit and at most 2 loops and 3 branches per route (section 11.1). Every logged episode
and every saved network passed the independent constraint check. Source [M]: `data/rl_full_check_shape1.json`.

**Mask runs, two seeds** (loops and branches blocked by the mask):

| Budget | Seed 1: routes | Seed 1: buses | Seed 1: delay saved | Seed 1: PCU trips | Seed 1: net PCU-km | Seed 2: routes | Seed 2: buses | Seed 2: delay saved | Seed 2: PCU trips | Seed 2: net PCU-km | **Mean delay saved** | Without the rules (mean) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 150 | 6 | 150 | 93.0 | 2,252 | 23,574 | 7 | 148 | 82.7 | 1,903 | 19,917 | **87.9** | 89.8 |
| 200 | 8 | 184 | 105.2 | 2,463 | 23,251 | 6 | 200 | 107.8 | 2,342 | 23,641 | **106.5** | 101.6 |
| 250 | 7 | 246 | 110.9 | 2,662 | 26,464 | 9 | 248 | 130.3 | 3,151 | 30,588 | **120.6** | 124.9 |
| 300 | 10 | 271 | 118.9 | 3,036 | 27,485 | 10 | 298 | 149.4 (seed 4) | 3,428 | 33,536 | **134.2** | 137.8 |
| 350 | 9 | 294 | 145.7 | 3,389 | 31,672 | 6 | 225 | 125.7 | 2,624 | 28,169 | **135.7** | 158.0 |

At 300 buses, seed 2 collapsed and was replaced by seed 4.

**Against OTP, inside the model** (128.4 PCU-h, 2,915 PCU trips, 25,989 net PCU-km, 175 buses):
- **Weighted view:** the two-seed mean is above OTP's score at 300 and 350 buses, and below it at 150–250. Three
  single networks are above it: 130.3 (248 buses), 149.4 (298) and 145.7 (294).
- **Straight-sum view:** those three networks also remove more PCU trips (3,151–3,428) and net PCU-km
  (30,588–33,536) than OTP.
- **Per bus:** 0.47–0.59 PCU-h per bus for the two-seed means, against OTP's 0.73. RL gets a larger total saving from
  a larger fleet, not more per bus.
- **What beating OTP here means.** These comparisons hold inside this model only. Three things stop them from
  showing that the RL networks would relieve real congestion more than OTP's: the model isn't calibrated against real
  traffic (section 4.5), so a network can score well on parts of it that are wrong; the agent was optimised against
  this very model, while OTP's routes were designed with a different one, which gives RL a home advantage; and OTP's
  network is our reconstruction (section 10.1).

**Mask or penalty for loops and branches** (seed 1; delay saved of the best network):

| Budget | Mask | Penalty 2 PCU-h | Penalty 5 PCU-h |
|---|---|---|---|
| 150 | **93.0** | 81.2 | 55.3 |
| 200 | **105.2** | 97.3 (replacement seed 11) | 79.5 |
| 250 | 110.9 | **116.9** | 22.6, collapsed |
| 300 | 118.9 | **132.3** | 12.7, collapsed |
| 350 | **145.7** | 117.8 | 96.9 (replacement seed 12) |

The mask gave the highest saving at 150, 200 and 350 buses. Penalty 2 gave the highest at 250 and 300, but allowed
up to 6 branches on a route. Penalty 5 was lowest at every budget and made 3 of its 5 runs collapse: a heavy penalty
teaches an early policy that building less is safer.

### 10.4 Second version of the route-shape rules

The first version measured loops and branches too narrowly, and routes still looked confusing (section 11.1). The
second version counts every sharp reversal and the loops formed by the return direction, with at most 1 loop and 2
branches per route (mask). Source [M]: `data/rl_full_check_shape2.json`.

| Budget | Seed 1: routes / buses / delay saved | Seed 2: routes / buses / delay saved | Seed 3: routes / buses / delay saved | **Mean delay saved** |
|---|---|---|---|---|
| 150 | 7 / 148 / 87.7 | 7 / 149 / 60.4 | 6 / 148 / 63.3 | **70.5** |
| 200 | 7 / 166 / 106.1 | 8 / 199 / 68.0 | 7 / 196 / 79.7 | **84.6** |
| 250 | 8 / 186 / 61.1 | 7 / 200 / 107.4 | 8 / 198 / 60.7 | **76.4** |
| 300 | 8 / 232 / 138.6 | 10 / 257 / 114.2 | 8 / 258 / 82.9 | **111.9** |
| 350 | 9 / 200 / 66.7 | 8 / 206 / 61.7 | collapsed | **64.2** (two seeds) |

The stricter rules cost a lot at most budgets: the means are 10–70 PCU-h below the first version's, and many networks
use far less than their budget (186 of 250 buses, 200 of 350), because routes are harder to finish. Two networks
remain strong: 138.6 PCU-h with 232 buses (300 budget) and 106.1 with 166 buses (200 budget). Even these still had
routes that drove the same road twice, as an animated replay of each route showed (section 11.1).

### 10.5 Third version, and loop routes: training collapsed

The third version forbade driving the same side of a road twice in a route's round trip (one pass on each side is
allowed), and a further version added one-way loop routes. **Most of these runs collapsed** early in training: the
policy learned to build only a few short routes and never recovered. No usable networks came out of them. Section 12
discusses this as an open challenge.

### 10.6 Final networks: second-version networks cleaned up after training

Instead of training for longer under rules that made training collapse, the two strongest second-version networks
(200 and 300 buses) were **fine-tuned by hand after training**. Each route was replayed as an animation, and
repeated runs (the same side of a road driven twice), back-and-forth runs at the ends of routes, and U-turns to stops
on the far side of a divided road were removed. The rules applied are:
- keep every stop the agent chose; a stop the bus now passes within 0.2 km on its own side of the road counts as
  kept;
- move a route's start or end to the real terminal of the road layout where the agent had placed it beyond;
- keep a short in-and-out run where it is the only way to reach a named stop (for example Big C on Chalermprakiat
  Ror 9 Road);
- give a return trip its own road path where the outbound's stops are on the other carriageway;
- serve a dead-end attraction with a one-way loop (Jungle Xtrem – Wat Chalong, 300 buses);
- check what a repeated run serves before removing it. On the 200-bus R4 and 300-bus R2 returns, a back-and-forth
  run near Memories of Thailand is the only pass within 350 m of Phuket airport; removing it halved the network's
  delay saved, so it was kept.

Tools: `tools/review_fix.py`, `tools/review_return_fix.py`, `tools/review_split.py`, `tools/review_full_check.py`
(section 14). Source [M]: `data/review_full_check.json`.

| Network | Routes | Buses | Delay saved (PCU-h) | PCU trips removed | Net PCU-km removed | Riders / day | PCU-h per bus |
|---|---|---|---|---|---|---|---|
| OTP, no LRT, 15 baht | 10 | 175 | 128.4 | 2,915 | 25,989 | 114,117 | 0.73 |
| 300 buses, as trained | 8 | 232 | 138.6 | 3,146 | 30,956 | 117,288 | 0.60 |
| **300 buses, cleaned up** | **8** | **221** | **140.7** | 3,120 | 31,044 | 116,406 | 0.64 |
| 200 buses, as trained | 7 | 166 | 106.1 | 2,549 | 24,509 | 96,440 | 0.64 |
| **200 buses, cleaned up** | **7** | **157** | **104.6** | 2,501 | 24,054 | 94,857 | 0.67 |

Removing the repeated runs cost almost nothing (within ±2 PCU-h, the full model's noise) and freed 9–11 buses,
because the cleaned routes are shorter. The cleaned 300-bus network saves 12.3 PCU-h more than OTP inside the model,
with 46 more buses.

**The final 300-bus network.** Each route runs both ways (red outbound, blue return beside it), except R6, a one-way
loop. Minutes after a route name are its peak headway.

![The final 300-bus network](figures/final_b300_network.png)

![Each route of the final 300-bus network](figures/final_b300_routes.png)

The interactive map `map/phuket_map.html` shows this network over the modelled peak-hour traffic. Figures:
`tools/final_figures.py`; map: `sim/make_map.py`.

### 10.7 The agent on Mandl's benchmark

The same policy network and PPO settings (`sim/rl.py`) were applied to Mandl's Swiss network: 15 nodes, 6 routes of
2–8 stops, 5-minute transfer penalty, objective average trip time (ATT)<sup>33</sup>; data from Ahern, Paz and
Corry<sup>18</sup>. The evaluator reproduces the published values exactly, for example ATT 10.27 for Mumford's
set<sup>34</sup> (`data/mandl_literature_check.json`).

**What this check covers.** The Phuket agent has changed a lot since (route-shape rules, capacity, collapse stop), but
those changes are in its Phuket environment, not in the policy network or PPO. Mandl uses the same policy and PPO
code with its own small environment (`sim/mandl.py`). So this check is still valid for the learning machinery: it
shows that the policy and training can find good networks on a standard problem. It says nothing about the Phuket
reward, constraints or traffic model.

| Method | ATT (min), best network | ATT, greedy policy |
|---|---|---|
| This agent, 10,000 episodes (mean of 5 seeds) [M: `data/mandl_run_s*/`] | 10.39 | 10.55 |
| Holliday and Dudek, neural evolutionary algorithm (mean of 10 seeds)<sup>26</sup> | 10.37 | – |
| Holliday and Dudek, RC-EA (mean of 10 seeds)<sup>26</sup> | 10.27 | – |
| Mumford<sup>34</sup> | 10.27 | – |
| Ahmed, Mumford and Kheiri<sup>35</sup> | 10.18 | – |
| Nayeem, Rahman and Rahman<sup>36</sup> | 10.12 | – |
| Lower bound (every trip on its shortest path, no transfer) | 10.0058 | – |

The construction policy reaches the level of a neural evolutionary algorithm; the best metaheuristics remain
0.1–0.3 minutes better.

---

## 11. Alignment and Safety

This RL agent has no general AI-safety risks. The risk is **specification gaming**: the agent optimises the reward
as written, and finds any gap between that reward and what we mean. That happened repeatedly during development, so
the reward gaps are treated as the main threat to the results.

### 11.1 Gaming that happened, and the fixes

| What the agent exploited | How it showed | Fix |
|---|---|---|
| A rough fleet estimate that undercounted buses by 35–55% [M] | Networks over budget | Exact fleet from cycle times, the same formula as the evaluator |
| A fallback that gave a route 15 min when no headway fit the budget | Routes added over budget anyway | Only STOP is allowed: the route is dropped, −1 |
| No capacity limit in the full model, and a proportional penalty in training | Credit for riders the buses couldn't carry; OTP's own network overstated (171.4 PCU-h without the limit, 128.4 with it) [M] | Capacity restraint in both evaluators: riders who don't fit stay in their mode |
| No rule on route shape | Routes that meander, loop back on themselves and branch off to single places and back, to pass more riders and congested roads: median directness 2.12 against 1.0–1.3 for five of OTP's six out-and-back routes [M] | First version of the route-shape rules (below) |
| Rules that measured loops and branches too narrowly | Spurs hidden inside candidate edges, loops formed by the return direction, routes passing the same place several times | Second version (below) |
| Repeated runs allowed by any loop or branch count | The same side of a road driven twice in a round trip, U-turns to stops on the far carriageway, back-and-forth at route ends | Third version (training collapsed), then clean-up after training (section 10.6) |

After the fixes, every checked network is within budget, with its fleet recounted independently.

**Why the agent bends routes.** The reward counts PCU removed and says nothing about how a route looks. A longer,
winding route passes more zones and more congested roads, and the only cost to the agent is buses. Many candidate
nodes are popular places on side streets, so calling at one means driving off the main road and back. Real bus
routes are kept fairly direct, because a detour costs every through rider time and makes the service hard to read.
In one case the repeated run was not a trick at all: the only road past Phuket airport is reached by a back-and-forth
run near Memories of Thailand, and removing it halved the network's delay saved (section 10.6).

**First version** (`SHAPE_GEOMETRIC = False`, `SIDE_RULE = False` in `sim/env.py`):

| Rule | Setting | Why this value |
|---|---|---|
| Loops | At most 2 per route. A loop is closed when a step comes back within 0.8 km of an earlier point on the route after at least 2 km of route since that point | One or two loops (a turn around a town centre or a terminal) are common in real networks; OTP's routes have 0–2 by the same measure [M] |
| Branches | At most 3 per route. A branch is a step that leaves a node back along the road the route arrived on | A few spurs to important places (a pier, a hospital) are reasonable; OTP's routes have 0–1 [M] |
| Directness | At every step, route km so far ≤ 1.6 × the shortest road km from the route's start to the current node + 3 km | The loop rule alone doesn't stop U-shapes and zigzags. 1.6 leaves room above OTP's direct routes (1.0–1.3); the 3 km lets a route start with a short local detour. The check applies at every step, so a route can't wander in the middle and straighten later |

Directness is always a mask. Loops and branches were tried as a mask and as a penalty of P PCU-h per extra loop or
branch, with P = 2 or 5 (`--shape=penalty --penalty=`). P is a judgement: P = 2 is about 10–15% of what a typical
route saves, P = 5 about 30%.

**Second version** (`SHAPE_GEOMETRIC = True`, `SIDE_RULE = False`). The first definitions were too narrow in three
ways. The fastest road path between two candidate nodes can itself go up a side road and back (177 of the 580
candidate edges do this in at least one direction [M]); a branch counted only when the route left along exactly the
same links it arrived on; and the loop rule looked only at the outbound direction. Only 24% of the first-version mask
routes pass the second-version definitions [M].

| Rule | First version | Second version |
|---|---|---|
| Branches | Exact turn-back between edges; at most 3 | Any reversal of more than 150° (heading over 150 m before and after), inside an edge's road path or where two edges meet; at most 2 |
| Loops | Outbound returns within 0.8 km of an earlier point after at least 2 km; at most 2 | The same, plus every stretch whose outbound and return roads run more than 0.8 km apart; at most 1 |
| Directness | 1.6 × shortest km from the start + 3 km, at every step | Unchanged |

**Third version** (`SIDE_RULE = True`). Animated replays of second-version routes still showed passes of the same
place several times, once on each side of the road in each direction. The third version allows each side of a road at
most once per round trip (outbound plus return), with a 0.06 km allowance inside junctions and a turnaround of up to
0.3 km only at a route's ends; `LOOP_ROUTES = True` adds one-way loop routes. Only 3 of the 116 best second-version
routes pass it [M]. Under this rule, most training runs collapsed (sections 10.5 and 12).

### 11.2 Open risks

| Risk | Evidence | Mitigation in place | Still open |
|---|---|---|---|
| **Proxy gap:** trained on the fast evaluator, judged on the full model | r = 0.88; some runs saved less in the full model after longer training while their training score rose [M] | Every reported result is re-scored by the full model | Re-score the top 5–10 networks of each run; rank by value, not episode return |
| **Winner's curse:** the best of thousands of episodes is partly selected for the fast evaluator's errors | Fast and full scores of the same network differ by up to 30 PCU-h [M] | Full-model re-check | As above |
| **Home advantage:** RL is optimised against this model; OTP's routes were designed with another, and our version of them is a reconstruction | Section 10.1 | Same evaluator for every network; OTP at its own headway | Give OTP the same headway tuning RL gets |
| **Selection across runs:** the highest of many settings and seeds flatters RL | Seeds differ by up to 34 PCU-h | Means of two or three seeds reported | More seeds |
| **Hand clean-up after training** | The final networks were edited by rules applied by hand (section 10.6) | Every edit re-scored in the full model; the trained networks are reported alongside | Build the same rules into training without collapse (section 12) |
| **Fitted parameters:** the agent will over-serve wherever the demand model is generous | B_E and B_L fitted to OTP forecasts | – | Sensitivity re-scores: demand ±20%, 30-baht fare, 50-passenger buses, B_E varied |
| **What the model can't see:** narrow or steep roads, turning space, terminals, depots | Hill roads to Patong and Kata–Karon | – | Engineering check of any network before it is recommended |
| **Training collapse** | 5 of 24 first-version runs; most third-version runs | Collapse stop inside training; collapsed runs replaced by new seeds | Section 12 |

### 11.3 Use of the results

This project studies RL as a method for determining bus routes; Phuket is the test case. Its routes are
**indicative**: they are research outputs of a model that isn't calibrated against real traffic, and they haven't
been tested in the real world. They are not recommendations, and a score above OTP's network doesn't mean they
would relieve congestion better than OTP's routes. OTP's network itself appears here only as this project's
reconstruction (section 10.1).

Before any of these routes could be considered for Phuket, it would need further study:

- a traffic model calibrated and validated against observed traffic, OD and ridership;
- the sensitivity re-scores above;
- a check against passengers' actual travel needs;
- an engineering check of the roads;
- an appraisal of ridership, operating cost, fares and economic return, which this objective doesn't consider;
- review by the planning agencies.

The model uses aggregate public data only, with no personal data.

---

## 12. Challenges and Future Work

1. **Fleet budget not enforced.** The first fleet estimate was a rough distance rule that undercounted buses by
   35–55%, and the agent used it. Fixed with the evaluator's exact cycle time, and the affected runs were retrained.
2. **A fallback headway broke the budget.** When no headway fit, the route got 15 min anyway. Now only STOP is
   allowed and the route is dropped.
3. **Capacity not limited.** The full model let routes carry 2–6 times their capacity [M], which overstated every
   network, OTP's too. A capacity restraint was added to both evaluators and every run was retrained.
4. **Fast vs full model.** The fast evaluator makes training possible, but it sometimes ranks networks differently
   from the full model. All results are re-scored in full.
5. **GPU memory.** Each run needs about 1.5 GB of video memory; more runs than fit spill into system memory and run
   far slower than on the CPU.
6. **A route that connects to no other.** In the final 300-bus network, R6 (the one-way loop Jungle Xtrem – Wat
   Chalong) shares no stop with any other route and has no stop within the 250 m transfer walk of one, so its riders
   can't change to the rest of the network [M]. The reward doesn't ask for connections: a route earns credit for the
   PCU it removes on its own, and transfers only help where they add riders. Future work should make connectivity part
   of the design, for example through a reward term for transfer opportunities, a mask that requires each new route to
   meet an earlier one, or a check after training that joins isolated routes to the network.
7. **Routes that zigzag, loop, branch and drive the same road twice, and training collapse.** This is the main open
   challenge. Each stricter version of the route-shape rules (section 11.1) removed one kind of odd route, but cost
   delay saved, and the strictest version, with or without loop routes, made most training runs collapse: the policy
   learned early that building little is safe and never recovered. The current fix is to **fine-tune the trained
   networks by hand after training** (section 10.6), which works but isn't RL. Future work should let the agent learn
   clean routes itself, for example by rethinking:
   - **the reward:** a term for route legibility or passenger detours, or a curriculum that starts loose and tightens
     the rules as training goes on;
   - **the penalties:** softer, graded penalties instead of hard masks, tuned so they don't teach the policy to build
     less;
   - **the topology:** a candidate graph with stops on both carriageways of divided roads and turnaround points at
     terminals, so a clean route is always available, and routes built from road paths rather than candidate edges;
   - **the action space:** explicit actions for loop routes, terminals and the return path;
   - **exploration:** entropy bonuses or restarts that keep an early policy from giving up.

---

## 13. Limitations

Limitations already discussed elsewhere (indicative routes and narrow objective, section 1 and 11.3; reconstructed
benchmark, section 10.1; partial calibration, section 4.5; fast-evaluator approximations, section 4.6; seeds, hand
clean-up and training collapse, sections 11.2 and 12) are not repeated here.

- **Demand from proxies:** places and population set the spatial pattern; the totals come from OTP's survey model
  and the counts.
- **Tourist modes** come from a 400-person survey without a nationality split (OTP<sup>2</sup>, s. 4.2.1.3); the split of
  rentals into car and motorbike is assumed.
- **Static peak-hour model:** no queues spilling back, no signal timing, one weekday morning peak hour.
- **Trucks** are poorly represented: the class factor is very low, and the truck OD needs better data.
- **Candidate graph:** RL routes can use only its 337 nodes and 580 edges (the roads of OTP's routes and of the town
  routes proposed by Siridhara and Wongchavalitkul<sup>4</sup> are included), and most
  candidate nodes sit on one carriageway of a divided road.
- **Route-shape thresholds** are judgements, not standards.
- **No road suitability check** for 12 m buses (width, grade, turning, terminals).
- **The LRT** is used only to read OTP's cases. RL networks are bus-only, and B_L is fitted to OTP's forecast without a
  capacity limit.

---

## 14. Files

```
RL_Bus/
├── README.md                     this file
├── requirements.txt              Python packages and versions
├── sim/                          model, environment and agent
│   ├── zones.py                  places + population -> zones and trip-ends
│   ├── network.py                OSM roads -> directed road graph
│   ├── elevation.py, terrain.py  elevation tiles; hill and curve slowdowns
│   ├── junctions.py              signal capacity and delay
│   ├── counts.py                 traffic counts -> road links
│   ├── assign.py                 Dijkstra, Frank-Wolfe user equilibrium, BPR (numba)
│   ├── model.py                  four-step demand model, parameters with sources
│   ├── calibrate.py, odme.py, speeds.py   partial calibration: trip length, class factors, OD correction, town speeds
│   ├── routes.py                 benchmark and today's routes traced on the roads
│   ├── lrt.py                    LRT phase 1 traced on the roads
│   ├── bus.py                    full bus evaluator: stops, mode choice, capacity, re-assignment
│   ├── candidates.py             337-node candidate graph for the agent
│   ├── fast.py                   fast evaluator for training (numba)
│   ├── env.py                    route-building environment: phases, masks, budget, capacity, route-shape rules, reward
│   ├── rl.py                     GNN policy and masked PPO; resume, GPU, collapse stop
│   ├── mandl.py                  the agent on Mandl's benchmark
│   └── make_map.py               interactive map -> map/phuket_map.html
├── tools/
│   ├── rl_full_check.py          re-score trained networks with the full model
│   ├── shape_check.py            independent check of budget and route-shape rules
│   ├── collapse_watch.py         flag runs whose policy has collapsed
│   ├── otp_fare_check.py         OTP routes at another fare (30 baht)
│   ├── doh_series.py             DOH AADT workbooks 2560-2568 -> Phuket stations
│   ├── review_fix.py             clean-up after training: ends and zigzags (section 10.6)
│   ├── review_return_fix.py      clean-up: return trips served from their own side of the road
│   ├── review_split.py           clean-up: keep the stops a straightened return passes
│   ├── review_edges.py           road paths for the clean-up that aren't candidate edges
│   ├── review_full_check.py      full-model scores of the cleaned-up networks
│   ├── served_places.py          helper for the clean-up: places a route still serves
│   ├── review_animations.py, route_animation.py, two_sided_demo.py   route animations used for the review
│   └── final_figures.py          README maps of the final network -> figures/
├── data/
│   ├── raw/                      inputs (section 3)
│   ├── cand_graph.json           candidate graph
│   ├── new_service.json          B_E, B_L and their targets
│   ├── base_*.npy/json           base year after the partial calibration
│   ├── bus_<scenario>.json       benchmark results
│   ├── rl_run_b<budget>_cap*/    training runs reported in section 10: best.json, greedy.json, log.csv, episodes.csv, policy.pt, ckpt.pt
│   ├── rl_full_check_norules.json, rl_full_check_shape1.json, rl_full_check_shape2.json   full-model scores of the trained networks
│   ├── review_fixed.json, review_backs/, review_extra_edges.json, review_full_check.json   final networks (section 10.6)
│   └── mandl_run_s*/             Mandl runs
├── figures/                      README figures
└── map/                          interactive map and its template
```

Run folder names: `b<budget>`, `_cap` (capacity-limited model), `_ext` (no route-shape rules, trained to 4,000
episodes), `_shape` (first-version rules, mask), `_shapepen2` / `_shapepen5` (penalty 2 or 5),
`_shape2` (second-version rules), `_s2`, `_s3` (seeds 2 and 3; `_s4`, `_s11`, `_s12` replacements for collapsed
runs).

---

## 15. Ethics Statement

This project is intended for research and educational purposes in reinforcement learning. The traffic model is only
partly calibrated and uses aggregate public data, with no personal data, so its routes are indicative, not
recommendations. Its main lesson applies to real transport planning: an agent optimises the objective it is given, not
the intent behind it. Here, rewarding only the PCU removed from congested roads led to routes that zigzag, repeat
roads and leave a route unconnected, so passengers' needs, connectivity and fairness should be designed into the
objective and checked explicitly, not assumed.

All data were collected from published reports, open data sets and public websites, with respect for privacy and
copyright: no personal data is used, and every source is credited in the references. Care has been taken to avoid
misuse of the model and to ensure responsible use of the technology, particularly in relation to surveillance,
personal data and public safety. The model works only with aggregate traffic and travel demand, not with individual
travellers, and its routes should not be used to plan a real bus service without the further study set out in
section 11.3.

---

## 16. Requirements and How to Run the Code

### Requirements

Tested with Python 3.11 on Windows 11. Versions used:

| Package | Version |
|---|---|
| python | 3.11.9 |
| numpy | 1.26.4 |
| numba | 0.61.0 |
| scipy | 1.13.1 |
| torch | 2.14.0 (CPU); 2.14.0+cu130 (GPU) |
| h3 | 4.5.0 |
| requests | 2.34.2 |
| truststore | 0.10.5 |
| pillow | 11.1.0 |
| matplotlib | 3.9.2 |
| openpyxl | 3.1.5 (only for `tools/doh_series.py`) |

Install with `pip install -r requirements.txt`. For a GPU, install a CUDA build of PyTorch (`--device=cuda`); the
evaluators run on the CPU either way. The first `network.py` and `terrain.py` runs download OpenStreetMap data and
elevation tiles; everything after that is offline.

### How to run the code

All commands run from the folder that contains `RL_Bus`.

**1. Build the base year and fit it to the counts** (about an hour):

```bash
python RL_Bus/sim/zones.py
python RL_Bus/sim/network.py
python RL_Bus/sim/terrain.py
python RL_Bus/sim/junctions.py
python RL_Bus/sim/counts.py
python RL_Bus/sim/calibrate.py 4 --fresh --beta=0.12
python RL_Bus/sim/odme.py 8
python RL_Bus/sim/speeds.py
python RL_Bus/sim/odme.py 8
```

**2. Benchmark and the agent's graph:**

```bash
python RL_Bus/sim/routes.py           # OTP's and today's routes on the roads
python RL_Bus/sim/lrt.py              # LRT phase 1
python RL_Bus/sim/bus.py              # benchmarks -> data/bus_<scenario>.json (fits B_E, B_L if missing)
python RL_Bus/sim/candidates.py       # candidate graph -> data/cand_graph.json
python RL_Bus/sim/fast.py --check     # fast evaluator against the full model
```

**3. Train** (one run per budget and setting; 4,000 episodes):

```bash
python RL_Bus/sim/rl.py 4000 --seed=1 --budget=300 --improve=0 --shape=mask --out=rl_run_b300_cap_shape2
python RL_Bus/sim/rl.py 4000 --seed=1 --budget=300 --improve=0 --shape=mask --out=rl_run_b300_cap_shape2 --device=cuda
```

The route-shape version is set by `SHAPE_RULES`, `SHAPE_GEOMETRIC`, `SIDE_RULE` and `LOOP_ROUTES` in
`sim/env.py`; `--shape=penalty --penalty=2` uses a penalty instead of the mask. A run that collapses stops itself
(`COLLAPSED.txt`); start a new seed.

**4. Check and re-score** (folder names without `rl_run_`):

```bash
python RL_Bus/tools/shape_check.py b300_cap_shape2
python RL_Bus/tools/rl_full_check.py b300_cap_shape2
```

**5. Final networks** (section 10.6): clean-up, full-model scores and figures:

```bash
python RL_Bus/tools/review_fix.py
python RL_Bus/tools/review_full_check.py --all-fixed --returns
python RL_Bus/tools/final_figures.py
python RL_Bus/sim/make_map.py         # -> map/phuket_map.html
```

**6. Mandl benchmark:**

```bash
python RL_Bus/sim/mandl.py check                    # evaluator against published route sets
python RL_Bus/sim/mandl.py train 10000 --seed=1
```

---

## 17. References

**Phuket and Thai transport studies**

1. Office of Transport and Traffic Policy and Planning. (2026). *A study and analysis of travel data by public
   transport in major regional cities: Final report* (FY2566 project). Ministry of Transport, Thailand. Chapter 5
   (surveys, Table 5.7-9) and Chapter 6, Phuket section 6.3.10 (Tables 6.3-110, 6.3-113, 6.3-116, 6.3-119, 6.3-121).
2. Office of Transport and Traffic Policy and Planning. (2026). *Public transport development plan and urban traffic
   development plan, Phuket* (Phuket volume of reference 1). Ministry of Transport, Thailand. Tables 4.1-1, 4.2-1,
   5.2-3, 5.2-4, 7.3-2 to 7.3-7; sections 4.2.1.3 and 7.7.
3. Office of Transport and Traffic Policy and Planning. (n.d.). *Development of master plan for public transport
   development in regional city: Final report, part 1*. King Mongkut's University of Technology Thonburi, Khon Kaen
   University and Suranaree University of Technology. Table 2.2.4-2.
4. Siridhara, S., & Wongchavalitkul, N. (2018). *การศึกษาพฤติกรรมการเดินทางและออกแบบระบบขนส่งมวลชนระบบรองของจังหวัดภูเก็ต*
   [A study of travel behavior and design of public transport feeder system in Phuket] (Final research report,
   Contract No. RDG60T0016). Faculty of Engineering, Mahidol University; Thailand Research Fund.

**Data**

5. Department of Highways. (2025). *Traffic volume on highways B.E. 2568* [Data set]. https://opendata.doh.go.th
6. Department of Highways. (2017–2025). *Traffic volume on highways B.E. 2560–2568* [Data sets].
   https://opendata.doh.go.th
7. Department of Rural Roads. (2026). *Traffic volume B.E. 2569* [Data set]. https://dataportal.drr.go.th
8. Ministry of Tourism and Sports. (2026). *Domestic tourism statistics 2025: Phuket* [Data set].
   https://www.mots.go.th
9. Airports of Thailand. (2026). *Air traffic statistics 2025: Phuket International Airport* [Data set].
10. Kontur. (2023). *Kontur Population: Thailand, 400 m H3 hexagons* (1 November 2023) [Data set]. CC BY 4.0.
11. OpenStreetMap contributors. (2026). *OpenStreetMap* [Data set]. ODbL 1.0. https://www.openstreetmap.org
12. Mapzen. (n.d.). *Terrain tiles* (terrarium format, based mainly on SRTM) [Data set]. Registry of Open Data on AWS.
13. Uber Technologies. (n.d.). *H3: A hexagonal hierarchical geospatial indexing system*. https://h3geo.org
14. phuketbus.cloud. (2026). *Stops and route shapes of the bus routes in service* [Website]. https://phuketbus.cloud
15. Deutsche Gesellschaft für Internationale Zusammenarbeit (GIZ). (2016). *Transport MRV report for Thailand*.
    Table 3-20.
16. Thairath. (2026, November). *Daily fuel price report* [News reports].
17. Selvakkumaran, S., & Limmeechokchai, B. (2015). Low carbon society scenario analysis of transport sector of an
    emerging economy: The AIM/Enduse modelling approach. *Energy Policy, 81*, 199–214.
    https://doi.org/10.1016/j.enpol.2014.10.005
18. Ahern, Z., Paz, A., & Corry, P. (2020). *Transit network design data* [Data set]. Queensland University of
    Technology. CC BY. Includes Mandl's network from Arbex's TransitNetworkDesign repository.

**Transport modelling methods**

19. Bureau of Public Roads. (1964). *Traffic assignment manual*. U.S. Department of Commerce.
20. Wardrop, J. G. (1952). Some theoretical aspects of road traffic research. *Proceedings of the Institution of
    Civil Engineers, 1*(3), 325–362.
21. Frank, M., & Wolfe, P. (1956). An algorithm for quadratic programming. *Naval Research Logistics Quarterly,
    3*(1–2), 95–110.
22. Webster, F. V. (1958). *Traffic signal settings* (Road Research Technical Paper No. 39). HMSO.
23. Spiess, H. (1990). *A gradient approach for the O-D matrix adjustment problem* (Publication No. 693). Centre de
    recherche sur les transports, Université de Montréal.
24. Ortúzar, J. de D., & Willumsen, L. G. (2011). *Modelling transport* (4th ed.). Wiley.
25. Highways England. (2020). *Design manual for roads and bridges*; Department for Transport, *TAG unit M3.1:
    Highway assignment modelling* (GEH criterion).

**RL and transit network design**

26. Holliday, A., & Dudek, G. (2025). Learning heuristics for transit network design and improvement with deep
    reinforcement learning. *Transportmetrica B: Transport Dynamics*. https://doi.org/10.1080/21680566.2025.2561863
27. Poudel, B., & Li, W. (2025). *Learning to design city-scale transit routes* (arXiv:2512.19767). arXiv.
    https://arxiv.org/abs/2512.19767
28. Darwish, A., Khalil, M., & Badawi, K. (2020). Optimising public bus transit networks using deep reinforcement
    learning. In *2020 IEEE 23rd International Conference on Intelligent Transportation Systems (ITSC)*.
    https://doi.org/10.1109/ITSC45102.2020.9294710
29. Yoo, S., Lee, J. B., & Han, H. (2023). A reinforcement learning approach for bus network design and frequency
    setting optimisation. *Public Transport, 15*, 503–534. https://doi.org/10.1007/s12469-022-00319-y
30. Wei, Y., Mao, M., Zhao, X., Zou, J., & An, P. (2020). City metro network expansion with reinforcement learning.
    In *Proceedings of the 26th ACM SIGKDD Conference on Knowledge Discovery and Data Mining* (pp. 2646–2656).
31. Cipriani, E., Gori, S., & Petrelli, M. (2012). A bus network design procedure with elastic demand for large urban
    areas. *Public Transport, 4*, 57–76.
32. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal policy optimization
    algorithms* (arXiv:1707.06347). arXiv.
33. Mandl, C. E. (1980). Evaluation and optimization of urban public transportation networks. *European Journal of
    Operational Research, 5*(6), 396–404.
34. Mumford, C. L. (2013). New heuristic and evolutionary operators for the multi-objective urban transit routing
    problem. In *2013 IEEE Congress on Evolutionary Computation* (pp. 939–946).
35. Ahmed, L., Mumford, C., & Kheiri, A. (2019). Solving urban transit route design problem using selection
    hyper-heuristics. *European Journal of Operational Research, 274*(2), 545–559.
36. Nayeem, M. A., Rahman, M. K., & Rahman, M. S. (2014). Transit network design by genetic algorithm with elitism.
    *Transportation Research Part C: Emerging Technologies, 46*, 30–45.
