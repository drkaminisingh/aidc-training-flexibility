*======================================================================
* Flexibility-aware scheduling of AI training load in a data centre
* LP at 5-min resolution (288 intervals per day), MIT GPU-cluster traces
*
*   Part A : base case, 10 Apr 2021
*   Part B : load sensitivity, training load -50% ... +50% (10 Apr 2021)
*   Part C : Monte Carlo with real day-to-day uncertainty
*            (random real load day out of 52 + random price deviations,
*             LP re-solved in every trial)
*
* UNITS (consistent throughout):
*   power  : kW      (input sheets are in W -> converted below)
*   energy : kWh     (power x dt, dt in hours)
*   price  : $/kWh
*   cost   : $
*======================================================================

option solprint = off, limrow = 0, limcol = 0;

Sets
    t        time intervals         /t1*t288/
    d        real load days (see sheet 'dates' in Data_days_MC.xlsx) /d1*d52/
    tr       Monte Carlo trials     /tr1*tr1000/
    horizon  /h1*h5/
    sc       load scenarios / m50, m30, m20, m15, m10, m05, base, p05, p10, p15, p20, p30, p50 /;
alias (t,tt);

*----------------------------------------------------------------------
* Parameters
*----------------------------------------------------------------------
Scalars
    dt            time step (h)
    flex_frac     fraction of training load that is shiftable      /0.3/
    alpha         facility overhead as fraction of IT load (PUE - 1 with PUE 1.2 as in the decomposition) /0.2/
    P_idle        idle IT power (kW)                               /18.608/
    P_aux_min     fixed facility load (kW) - zero as all facility load is in alpha /0/
    peak_on       1 = shifting may not raise the facility peak of the day, 0 = no peak limit /1/
    peak_red      extra required cut in facility peak (0.05 means 5 percent)  /0/
    scale_inf     1 = also scale inference load in Part B, 0 = training only   /0/
    sig_c         std of random price deviation per interval (0.05 means 5 percent) /0.05/
    z90           normal quantile for a P5-P95 band                /1.6449/
    P_rated       maximum rated IT capacity (kW)
    P_peak_cap    facility peak limit of the day being solved (kW)
    dd            index of the real day drawn in a trial;

Parameters
    c0(t)           price profile as loaded ($ per kWh)
    c(t)            price used in the model ($ per kWh)
    P_train(t)      training load used in the model (kW)
    P_inf(t)        inference load used in the model (kW)
    P_train0(t)     training load 10 Apr 2021 (kW)
    P_inf0(t)       inference load 10 Apr 2021 (kW)
    Ptr_d(d,t)      training load of every real day (kW)
    Pinf_d(d,t)     inference load of every real day (kW)
    P_fix_train(t)  non-shiftable part of training load (kW)
    s_base(t)       shiftable training load on its original schedule (kW)
    P_IT_base(t)    IT load without shifting (kW)
    P_total_base(t) facility load without shifting (kW)
    days_h(horizon) number of days in each horizon / h1 7, h2 30, h3 91, h4 182, h5 365 /
    lf(sc)          change in load (fraction)
        / m50 -0.50, m30 -0.30, m20 -0.20, m15 -0.15, m10 -0.10, m05 -0.05, base 0,
          p05  0.05, p10  0.10, p15  0.15, p20  0.20, p30  0.30, p50  0.50 /;

*----------------------------------------------------------------------
* Data (load sheets in W; price in $/kWh)
*----------------------------------------------------------------------
$call gdxxrw Data.xlsx  par=c0      rng=Sheet1!A2:B289 rdim=1 cdim=0
$call gdxxrw Data2.xlsx par=P_train rng=Sheet1!A2:B289 rdim=1 cdim=0
$call gdxxrw Data3.xlsx par=P_inf   rng=Sheet1!A2:B289 rdim=1 cdim=0
$call gdxxrw Data_days_MC.xlsx par=Ptr_d rng=train!A1 rdim=1 cdim=1 par=Pinf_d rng=inf!A1 rdim=1 cdim=1
$gdxIn Data.gdx
$load c0
$gdxIn
$gdxIn Data2.gdx
$load P_train
$gdxIn
$gdxIn Data3.gdx
$load P_inf
$gdxIn
$gdxIn Data_days_MC.gdx
$load Ptr_d Pinf_d
$gdxIn

* ---- unit conversion: W -> kW ----
P_train(t)  = P_train(t)  / 1000;
P_inf(t)    = P_inf(t)    / 1000;
Ptr_d(d,t)  = Ptr_d(d,t)  / 1000;
Pinf_d(d,t) = Pinf_d(d,t) / 1000;
P_train0(t) = P_train(t);
P_inf0(t)   = P_inf(t);
c(t)        = c0(t);
dt          = 5/60;

* IT capacity of the cluster: highest IT load observed over all 52 real days.
* If you know the nameplate capacity, replace this line with e.g.  P_rated = 4500;
P_rated = smax((d,t), P_idle + Pinf_d(d,t) + Ptr_d(d,t));

* ---- derived inputs (10 Apr 2021) ----
P_fix_train(t)  = (1 - flex_frac) * P_train(t);
s_base(t)       = flex_frac * P_train(t);
P_IT_base(t)    = P_idle + P_inf(t) + P_train(t);
P_total_base(t) = P_aux_min + (1 + alpha) * P_IT_base(t);
P_peak_cap      = (1 - peak_red) * smax(t, P_total_base(t));

display P_rated, P_peak_cap;

*----------------------------------------------------------------------
* Variables
*----------------------------------------------------------------------
Positive Variables
    s(t)        shiftable training load after rescheduling (kW)
    P_IT(t)     IT load (kW)
    P_total(t)  facility load (kW);
Free Variable
    Z           daily electricity cost ($);

s.up(t) = flex_frac * smax(tt, P_train(tt));

*----------------------------------------------------------------------
* Equations
*----------------------------------------------------------------------
Equations
    obj               daily electricity cost
    IT_def(t)         IT load balance
    total_def(t)      facility load balance
    energy_balance    shiftable training energy is conserved over the day
    capacity_limit(t) IT capacity
    peak_limit(t)     facility peak may not exceed the day's peak without shifting;

obj..               Z =e= sum(t, c(t) * P_total(t) * dt);
IT_def(t)..         P_IT(t) =e= P_idle + P_inf(t) + P_fix_train(t) + s(t);
total_def(t)..      P_total(t) =e= P_aux_min + (1 + alpha) * P_IT(t);
energy_balance..    sum(t, s(t) * dt) =e= sum(t, s_base(t) * dt);
capacity_limit(t).. P_IT(t) =l= P_rated;
peak_limit(t)$(peak_on = 1).. P_total(t) =l= P_peak_cap;

Model load_shift /all/;
option lp = cplex;
load_shift.solvelink = 5;

*======================================================================
* PART A: base case, 10 Apr 2021
*======================================================================
Solve load_shift using lp minimizing Z;
abort$(load_shift.modelstat <> 1) "Part A: LP not solved to optimality - check P_rated / peak_red";

Scalars
    baseline_cost  cost without shifting ($)
    daily_sav      cost saving ($ per day)
    daily_load     training energy moved into new intervals (kWh per day)
    peak_base      facility peak without shifting (kW)
    peak_opt       facility peak with shifting (kW);

baseline_cost = sum(t, c(t) * P_total_base(t) * dt);
daily_sav     = baseline_cost - Z.l;
daily_load    = sum(t$((s.l(t) - s_base(t)) > 1e-6), s.l(t) - s_base(t)) * dt;
peak_base     = smax(t, P_total_base(t));
peak_opt      = smax(t, P_total.l(t));

display baseline_cost, Z.l, daily_sav, daily_load, peak_base, peak_opt;

Parameter report(t,*);
report(t,'price')        = c(t);
report(t,'s_base')       = s_base(t);
report(t,'s')            = s.l(t);
report(t,'P_fix_train')  = P_fix_train(t);
report(t,'P_IT')         = P_IT.l(t);
report(t,'P_total_base') = P_total_base(t);
report(t,'P_total')      = P_total.l(t);
display report;

execute_unload 'load.gdx' report, baseline_cost, daily_sav, daily_load, peak_base, peak_opt;

*======================================================================
* PART B: load sensitivity (10 Apr 2021)
* Training load (and inference load if scale_inf = 1) is scaled by
* (1 + lf) and the LP is re-solved for each case.
*======================================================================
Parameters
    sens(sc,*)              daily results per scenario
    sens_h(sc,horizon,*)    results per scenario and horizon;

loop(sc,
    P_train(t) = P_train0(t) * (1 + lf(sc));
    P_inf(t)   = P_inf0(t) * (1 + lf(sc)$(scale_inf = 1));
    c(t)       = c0(t);

    P_fix_train(t)  = (1 - flex_frac) * P_train(t);
    s_base(t)       = flex_frac * P_train(t);
    P_IT_base(t)    = P_idle + P_inf(t) + P_train(t);
    P_total_base(t) = P_aux_min + (1 + alpha) * P_IT_base(t);
    P_peak_cap      = (1 - peak_red) * smax(t, P_total_base(t));
    s.up(t)         = flex_frac * smax(tt, P_train(tt));

    Solve load_shift using lp minimizing Z;

    sens(sc,'load_change') = lf(sc);
    sens(sc,'modelstat')   = load_shift.modelstat;
    if(load_shift.modelstat = 1,
        sens(sc,'baseline_cost_USD') = sum(t, c(t) * P_total_base(t) * dt);
        sens(sc,'opt_cost_USD')      = Z.l;
        sens(sc,'saving_USD_day')    = sens(sc,'baseline_cost_USD') - Z.l;
        sens(sc,'saving_pct')        = 100 * sens(sc,'saving_USD_day') / sens(sc,'baseline_cost_USD');
        sens(sc,'shifted_kWh_day')   = sum(t$((s.l(t) - s_base(t)) > 1e-6), s.l(t) - s_base(t)) * dt;
        sens(sc,'peak_base_kW')      = smax(t, P_total_base(t));
        sens(sc,'peak_opt_kW')       = smax(t, P_total.l(t));

        sens_h(sc,horizon,'days')        = days_h(horizon);
        sens_h(sc,horizon,'saving_USD')  = days_h(horizon) * sens(sc,'saving_USD_day');
        sens_h(sc,horizon,'shifted_MWh') = days_h(horizon) * sens(sc,'shifted_kWh_day') / 1000;
    );
);

option sens:2:1:1, sens_h:2:2:1;
display sens, sens_h;
execute_unload 'sensitivity.gdx' sens, sens_h;
execute 'gdxxrw sensitivity.gdx o=sensitivity.xlsx par=sens rng=daily!A1 par=sens_h rng=horizons!A1';

*======================================================================
* PART C: Monte Carlo with real day-to-day uncertainty
* Each trial:
*   1. draws one of the 52 real MIT load days at random (training and
*      inference profiles of that day, so real variation in level and shape),
*   2. adds a random deviation to the price in every interval
*      c(t) = c0(t) * (1 + sig_c * N(0,1)),
*   3. re-solves the LP and records the outcome.
* Horizon totals are sums of D independent days: mean = D * daily mean,
* std = sqrt(D) * daily std, with daily mean and std taken from the trials
* (checked against direct resampling of the trials: agreement within ~1%).
*======================================================================
execseed = 12345;

Parameters
    mc(tr,*)            outcome of each trial
    mc_stats(*)         daily statistics over all trials
    mc_h(horizon,*)     horizon statistics;
Scalar nok number of trials solved to optimality;

loop(tr,
    dd = uniformint(1, card(d));
    P_train(t) = sum(d$(ord(d) = dd), Ptr_d(d,t));
    P_inf(t)   = sum(d$(ord(d) = dd), Pinf_d(d,t));
    c(t)       = max(0, c0(t) * (1 + sig_c * normal(0,1)));

    P_fix_train(t)  = (1 - flex_frac) * P_train(t);
    s_base(t)       = flex_frac * P_train(t);
    P_IT_base(t)    = P_idle + P_inf(t) + P_train(t);
    P_total_base(t) = P_aux_min + (1 + alpha) * P_IT_base(t);
    P_peak_cap      = (1 - peak_red) * smax(t, P_total_base(t));
    s.up(t)         = flex_frac * smax(tt, P_train(tt));

    Solve load_shift using lp minimizing Z;

    mc(tr,'day')       = dd;
    mc(tr,'modelstat') = load_shift.modelstat;
    if(load_shift.modelstat = 1,
        mc(tr,'baseline_cost_USD') = sum(t, c(t) * P_total_base(t) * dt);
        mc(tr,'saving_USD_day')    = mc(tr,'baseline_cost_USD') - Z.l;
        mc(tr,'shifted_kWh_day')   = sum(t$((s.l(t) - s_base(t)) > 1e-6), s.l(t) - s_base(t)) * dt;
        mc(tr,'peak_base_kW')      = smax(t, P_total_base(t));
        mc(tr,'peak_opt_kW')       = smax(t, P_total.l(t));
    );
);

nok = sum(tr$(mc(tr,'modelstat') = 1), 1);
mc_stats('trials_ok')        = nok;
mc_stats('saving_mean')      = sum(tr$(mc(tr,'modelstat') = 1), mc(tr,'saving_USD_day')) / nok;
mc_stats('saving_std')       = sqrt( sum(tr$(mc(tr,'modelstat') = 1),
                                 sqr(mc(tr,'saving_USD_day') - mc_stats('saving_mean'))) / (nok - 1) );
mc_stats('saving_min')       = smin(tr$(mc(tr,'modelstat') = 1), mc(tr,'saving_USD_day'));
mc_stats('saving_max')       = smax(tr$(mc(tr,'modelstat') = 1), mc(tr,'saving_USD_day'));
mc_stats('shifted_mean')     = sum(tr$(mc(tr,'modelstat') = 1), mc(tr,'shifted_kWh_day')) / nok;
mc_stats('shifted_std')      = sqrt( sum(tr$(mc(tr,'modelstat') = 1),
                                 sqr(mc(tr,'shifted_kWh_day') - mc_stats('shifted_mean'))) / (nok - 1) );
mc_stats('shifted_min')      = smin(tr$(mc(tr,'modelstat') = 1), mc(tr,'shifted_kWh_day'));
mc_stats('shifted_max')      = smax(tr$(mc(tr,'modelstat') = 1), mc(tr,'shifted_kWh_day'));

mc_h(horizon,'days')             = days_h(horizon);
mc_h(horizon,'saving_mean_USD')  = days_h(horizon) * mc_stats('saving_mean');
mc_h(horizon,'saving_P5_USD')    = mc_h(horizon,'saving_mean_USD') - z90 * sqrt(days_h(horizon)) * mc_stats('saving_std');
mc_h(horizon,'saving_P95_USD')   = mc_h(horizon,'saving_mean_USD') + z90 * sqrt(days_h(horizon)) * mc_stats('saving_std');
mc_h(horizon,'shifted_mean_MWh') = days_h(horizon) * mc_stats('shifted_mean') / 1000;
mc_h(horizon,'shifted_P5_MWh')   = mc_h(horizon,'shifted_mean_MWh') - z90 * sqrt(days_h(horizon)) * mc_stats('shifted_std') / 1000;
mc_h(horizon,'shifted_P95_MWh')  = mc_h(horizon,'shifted_mean_MWh') + z90 * sqrt(days_h(horizon)) * mc_stats('shifted_std') / 1000;

option mc_h:2:1:1;
display mc_stats, mc_h;

execute_unload 'montecarlo.gdx' mc, mc_stats, mc_h;
execute 'gdxxrw montecarlo.gdx o=montecarlo.xlsx par=mc rng=trials!A1 par=mc_stats rng=daily_stats!A1 rdim=1 par=mc_h rng=horizons!A1';

*======================================================================
* PART D: sensitivity to the shiftable fraction f_flex
* For f_flex = 0.1 ... 1.0, the LP is solved for each of the 52 real
* days with the base price profile c0(t) (no price noise).
* Results per f_flex and day go to fflex.xlsx; the paper reports the
* mean, P5 and P95 over days, the days with a lowered peak and the
* median peak cut on those days (computed in Excel from sheet 'by_day').
*======================================================================
Sets
    fl   shiftable-fraction cases / f01*f10 /;
Parameter fval(fl) shiftable fraction
    / f01 0.1, f02 0.2, f03 0.3, f04 0.4, f05 0.5, f06 0.6, f07 0.7, f08 0.8, f09 0.9, f10 1.0 /;
Parameters
    fx(fl,d,*)     result of each case and day
    fx_sum(fl,*)   summary over the 52 days;

loop((fl,d),
    flex_frac  = fval(fl);
    P_train(t) = Ptr_d(d,t);
    P_inf(t)   = Pinf_d(d,t);
    c(t)       = c0(t);

    P_fix_train(t)  = (1 - flex_frac) * P_train(t);
    s_base(t)       = flex_frac * P_train(t);
    P_IT_base(t)    = P_idle + P_inf(t) + P_train(t);
    P_total_base(t) = P_aux_min + (1 + alpha) * P_IT_base(t);
    P_peak_cap      = (1 - peak_red) * smax(t, P_total_base(t));
    s.up(t)         = flex_frac * smax(tt, P_train(tt));

    Solve load_shift using lp minimizing Z;

    fx(fl,d,'f_flex')    = flex_frac;
    fx(fl,d,'modelstat') = load_shift.modelstat;
    if(load_shift.modelstat = 1,
        fx(fl,d,'baseline_cost_USD') = sum(t, c(t) * P_total_base(t) * dt);
        fx(fl,d,'saving_USD_day')    = fx(fl,d,'baseline_cost_USD') - Z.l;
        fx(fl,d,'shifted_kWh_day')   = sum(t$((s.l(t) - s_base(t)) > 1e-6), s.l(t) - s_base(t)) * dt;
        fx(fl,d,'shiftable_kWh_day') = sum(t, s_base(t)) * dt;
        fx(fl,d,'peak_base_kW')      = smax(t, P_total_base(t));
        fx(fl,d,'peak_opt_kW')       = smax(t, P_total.l(t));
        fx(fl,d,'peak_cut_pct')      = 100 * (fx(fl,d,'peak_base_kW') - fx(fl,d,'peak_opt_kW')) / fx(fl,d,'peak_base_kW');
    );
);
flex_frac = 0.3;

fx_sum(fl,'f_flex')          = fval(fl);
fx_sum(fl,'days_ok')         = sum(d$(fx(fl,d,'modelstat') = 1), 1);
fx_sum(fl,'saving_mean_USD') = sum(d, fx(fl,d,'saving_USD_day')) / card(d);
fx_sum(fl,'shifted_mean_kWh')= sum(d, fx(fl,d,'shifted_kWh_day')) / card(d);
fx_sum(fl,'USD_per_MWh')     = sum(d, fx(fl,d,'saving_USD_day')) / (sum(d, fx(fl,d,'shifted_kWh_day')) / 1000);
fx_sum(fl,'days_peak_lowered') = sum(d$(fx(fl,d,'peak_cut_pct') > 1e-4), 1);

option fx_sum:2:1:1;
display fx_sum;
execute_unload 'fflex.gdx' fx, fx_sum;
execute 'gdxxrw fflex.gdx o=fflex.xlsx par=fx_sum rng=summary!A1 par=fx rng=by_day!A1 rdim=2 cdim=1';
