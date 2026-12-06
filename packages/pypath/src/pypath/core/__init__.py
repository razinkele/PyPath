"""
Core module for PyPath.

Contains the main Ecopath and Ecosim implementations.
"""

# Auto-patch RsimScenario with environmental forcing support
from pypath.core import (
    ecosim_environmental_forcing as _ecosim_env_forcing_,  # noqa: F401
)

# Auto-patch RsimScenario with ramping support
from pypath.core import ecosim_ramping as _ecosim_ramping_  # noqa: F401

# Auto-patch RsimScenario with recruitment support
from pypath.core import ecosim_recruitment as _ecosim_recruitment_  # noqa: F401
from pypath.core.adjustments import (
    adjust_fishing,
    adjust_forcing,
    adjust_group_parameter,
    adjust_scenario,
    create_fishing_ramp,
    create_pulse_forcing,
    create_seasonal_forcing,
    set_handling_time,
    set_vulnerability,
)
from pypath.core.analysis import (
    NetworkIndices,
    calculate_network_indices,
    check_ecopath_balance,
    check_ecosim_stability,
    compare_scenarios,
    export_ecopath_to_dataframe,
    export_ecosim_to_dataframe,
    keystoneness_index,
    mixed_trophic_impacts,
    summarize_ecosim_output,
)
from pypath.core.autofix import (
    AutofixResult,
    autofix_parameters,
    diagnose_crash_causes,
    validate_and_fix_scenario,
)
from pypath.core.ecopath import EweDetritusFate, Rpath, ewe_detritus_fate, rpath
from pypath.core.ecosim import (
    RsimFishing,
    RsimForcing,
    RsimOutput,
    RsimParams,
    RsimScenario,
    RsimState,
    RunCancelled,
    default_fast_group_rule,
    integrate_groups,
    rsim_fishing,
    rsim_forcing,
    rsim_params,
    rsim_run,
    rsim_scenario,
    rsim_state,
    substep_check,
)
from pypath.core.ecosim_deriv import (
    deriv_vector,
    integrate_ab,
    integrate_rk4,
    mediation_function,
    prey_switching,
    primary_production_forcing,
    run_ecosim,
)
from pypath.core.ensemble import (
    EnsembleResult,
    ensemble_statistics,
    get_ensemble_confidence_intervals,
    run_ensemble_rpath,
)

# Environmental forcing classes
from pypath.core.environmental_forcing import (
    ClimateForcing,
    EnvironmentalForcing,
    HabitatProductivity,
    OceanographicForcing,
    interpolate_timeseries,
    normalize_forcing_factor,
    validate_time_series,
)
from pypath.core.fishing_management import (
    DynamicLogisticSelectivity,
    FishingOptimization,
    SelectivityPattern,
    SpatialSelectivity,
    TimeVaryingSelectivity,
)
from pypath.core.metabolism import (
    MetabolicModel,
    TemperatureDependence,
    apply_size_dependent_rates,
    compute_temperature_adjusted_metabolism,
)
from pypath.core.params import (
    RpathParams,
    RpathStanzaParams,
    check_rpath_params,
    create_rpath_params,
    get_groups_by_type,
    read_rpath_params,
    write_rpath_params,
)
from pypath.core.ramping import (
    LinearRamp,
    PolynomialRamp,
    RampingFunction,
    SplineRamp,
    StepwiseRamp,
)
from pypath.core.recruitment import (
    BevertonHoltRecruitment,
    LarvalConnectivity,
    MyersRecruitment,
    RecruitmentModel,
    RickerRecruitment,
    normalize_ssb_effect,
    validate_recruitment_params,
)
from pypath.core.sampling import (
    EcopathDietCompSample,
    EcopathGroupCatchSample,
    EcopathGroupSample,
    SampleContainer,
    add_sampling_to_params,
    apply_samples_to_derivatives,
    validate_samples,
)
from pypath.core.sensitivity_analysis import (
    RiskAssessment,
    SensitivityAnalyzer,
    UncertaintyPropagation,
)
from pypath.core.stanzas import (
    EcosimStanzaParams,
    RsimStanzas,
    RsimStanzaState,
    StanzaGroup,
    StanzaIndividual,
    calculate_survival,
    create_stanza_params,
    rpath_stanzas,
    rsim_stanzas,
    split_set_pred,
    split_update,
    von_bertalanffy_consumption,
    von_bertalanffy_weight,
)

# Optimization (optional - requires scikit-optimize)
try:
    from pypath.core.optimization import (
        HAS_SKOPT,
        EcosimOptimizer,
        OptimizationResult,
        log_likelihood,
        mean_absolute_percentage_error,
        mean_squared_error,
        normalized_root_mean_squared_error,
        plot_fit,
        plot_optimization_results,
    )

    # Reflect actual availability of scikit-optimize
    HAS_OPTIMIZATION = bool(HAS_SKOPT)
except ImportError:
    HAS_OPTIMIZATION = False
from pypath.core.calibration import (
    CalibrationResult,
    EweSSResult,
    ewe_sum_of_squares,
    fit_to_timeseries,
)
from pypath.core.mediation import (
    MediationCollection,
    MediationLink,
    MediationShape,
    make_negative_shape,
    make_positive_shape,
    make_ushape,
)
from pypath.core.plotting import (
    HAS_NETWORKX,
    HAS_PLOTLY,
    plot_biomass,
    plot_biomass_grid,
    plot_catch,
    plot_ecosim_summary,
    plot_foodweb,
    plot_mti_heatmap,
    plot_trophic_spectrum,
    save_plots,
)
from pypath.core.timeseries import (
    DATTYPE_ABS_BIOMASS,
    DATTYPE_CATCH,
    DATTYPE_EFFORT,
    DATTYPE_FISHING_MORTALITY,
    DATTYPE_FORCED_BIOMASS,
    DATTYPE_REL_BIOMASS,
    EweTimeSeries,
    EweTimeSeriesCollection,
    apply_timeseries_drivers,
    load_timeseries,
)

# Monte Carlo / Pedigree / Sensitivity (optional)
try:
    from pypath.core.montecarlo import (
        HAS_JOBLIB,
        MCConfig,
        MCResult,
        run_montecarlo,
    )
    from pypath.core.pedigree import (
        DietDistribution,
        PedigreeConfig,
        ScalarDistribution,
        apply_sample,
        build_distributions,
        sample_parameters,
    )
    from pypath.core.sensitivity import (
        HAS_SALIB,
        MorrisResult,
        SensitivityConfig,
        SobolResult,
        run_sensitivity,
    )

    HAS_MONTECARLO = True
except ImportError:
    HAS_MONTECARLO = False

try:
    from pypath.core.ecotracer import (
        EcotracerParams,
        EcotracerResult,
        create_ecotracer_params,
        ecotracer_deriv,
        ecotracer_step,
    )

    HAS_ECOTRACER = True
except ImportError:
    HAS_ECOTRACER = False

try:
    from pypath.core.fleet_dynamics import (
        FleetDynamicsResult,
        FleetEconParams,
        apply_quota_caps,
        create_fleet_econ_params,
        fleet_dynamics_step,
    )

    HAS_FLEET_DYNAMICS = True
except ImportError:
    HAS_FLEET_DYNAMICS = False

from pypath.core.indicators import (
    EcosystemIndicators,
    FlowAnalysis,
    SystemMaturityIndices,
    ecosystem_indicators,
    ecosystem_indicators_timeseries,
    ewe_total_system_throughput,
    finn_cycling_index,
    flow_analysis,
    flow_analysis_from_matrix,
    system_maturity,
    transfer_efficiency,
)

__all__ = [
    # Ecopath
    "RpathParams",
    "create_rpath_params",
    "get_groups_by_type",
    "read_rpath_params",
    "write_rpath_params",
    "check_rpath_params",
    "Rpath",
    "EweDetritusFate",
    "ewe_detritus_fate",
    # Ensemble
    "EnsembleResult",
    "run_ensemble_rpath",
    "get_ensemble_confidence_intervals",
    "ensemble_statistics",
    # Sampling
    "SampleContainer",
    "EcopathGroupSample",
    "EcopathDietCompSample",
    "EcopathGroupCatchSample",
    "add_sampling_to_params",
    "apply_samples_to_derivatives",
    "validate_samples",
    "rpath",
    # Ecosim
    "RsimParams",
    "RsimState",
    "RsimForcing",
    "RsimFishing",
    "RsimScenario",
    "RsimOutput",
    "rsim_params",
    "rsim_state",
    "rsim_forcing",
    "rsim_fishing",
    "rsim_scenario",
    "integrate_groups",
    "substep_check",
    "default_fast_group_rule",
    "rsim_run",
    "RunCancelled",
    # Ramping
    "RampingFunction",
    "LinearRamp",
    "PolynomialRamp",
    "StepwiseRamp",
    "SplineRamp",
    # Environmental Forcing
    "EnvironmentalForcing",
    "HabitatProductivity",
    "OceanographicForcing",
    "ClimateForcing",
    "validate_time_series",
    "interpolate_timeseries",
    "normalize_forcing_factor",
    # Recruitment
    "RecruitmentModel",
    "LarvalConnectivity",
    "RickerRecruitment",
    "BevertonHoltRecruitment",
    "MyersRecruitment",
    "validate_recruitment_params",
    "normalize_ssb_effect",
    # Metabolism
    "MetabolicModel",
    "TemperatureDependence",
    "apply_size_dependent_rates",
    "compute_temperature_adjusted_metabolism",
    # Fishing management
    "SelectivityPattern",
    "DynamicLogisticSelectivity",
    "TimeVaryingSelectivity",
    "SpatialSelectivity",
    "FishingOptimization",
    # Sensitivity & uncertainty analysis
    "SensitivityAnalyzer",
    "UncertaintyPropagation",
    "RiskAssessment",
    # Stanzas
    "StanzaGroup",
    "StanzaIndividual",
    "RpathStanzaParams",
    "EcosimStanzaParams",
    "RsimStanzas",
    "RsimStanzaState",
    "von_bertalanffy_weight",
    "von_bertalanffy_consumption",
    "calculate_survival",
    "rpath_stanzas",
    "rsim_stanzas",
    "split_update",
    "split_set_pred",
    "create_stanza_params",
    # Adjustments
    "adjust_fishing",
    "adjust_forcing",
    "adjust_scenario",
    "set_vulnerability",
    "set_handling_time",
    "adjust_group_parameter",
    "create_fishing_ramp",
    "create_pulse_forcing",
    "create_seasonal_forcing",
    # Derivatives
    "deriv_vector",
    "integrate_rk4",
    "integrate_ab",
    "run_ecosim",
    "prey_switching",
    "mediation_function",
    "primary_production_forcing",
    # Analysis
    "mixed_trophic_impacts",
    "keystoneness_index",
    "calculate_network_indices",
    "NetworkIndices",
    "summarize_ecosim_output",
    "compare_scenarios",
    "check_ecopath_balance",
    "check_ecosim_stability",
    "export_ecopath_to_dataframe",
    "export_ecosim_to_dataframe",
    # Autofix
    "AutofixResult",
    "diagnose_crash_causes",
    "autofix_parameters",
    "validate_and_fix_scenario",
    # Optimization
    "HAS_OPTIMIZATION",
    "EcosimOptimizer",
    "OptimizationResult",
    "mean_squared_error",
    "mean_absolute_percentage_error",
    "normalized_root_mean_squared_error",
    "log_likelihood",
    "plot_optimization_results",
    "plot_fit",
    # Plotting
    "plot_foodweb",
    "plot_biomass",
    "plot_catch",
    "plot_biomass_grid",
    "plot_trophic_spectrum",
    "plot_mti_heatmap",
    "plot_ecosim_summary",
    "save_plots",
    "HAS_NETWORKX",
    "HAS_PLOTLY",
    # Time series
    "DATTYPE_ABS_BIOMASS",
    "DATTYPE_CATCH",
    "DATTYPE_EFFORT",
    "DATTYPE_FISHING_MORTALITY",
    "DATTYPE_FORCED_BIOMASS",
    "DATTYPE_REL_BIOMASS",
    "EweTimeSeries",
    "EweTimeSeriesCollection",
    "apply_timeseries_drivers",
    "load_timeseries",
    # Calibration
    "CalibrationResult",
    "EweSSResult",
    "ewe_sum_of_squares",
    "fit_to_timeseries",
    # Mediation
    "MediationShape",
    "MediationLink",
    "MediationCollection",
    "make_positive_shape",
    "make_negative_shape",
    "make_ushape",
    # Pedigree & Monte Carlo
    "HAS_MONTECARLO",
    "PedigreeConfig",
    "ScalarDistribution",
    "DietDistribution",
    "build_distributions",
    "sample_parameters",
    "apply_sample",
    "MCConfig",
    "MCResult",
    "run_montecarlo",
    "HAS_JOBLIB",
    # Sensitivity
    "MorrisResult",
    "SobolResult",
    "SensitivityConfig",
    "run_sensitivity",
    "HAS_SALIB",
    # Ecotracer
    "HAS_ECOTRACER",
    "EcotracerParams",
    "EcotracerResult",
    "create_ecotracer_params",
    "ecotracer_deriv",
    "ecotracer_step",
    # Fleet dynamics
    "HAS_FLEET_DYNAMICS",
    "FleetEconParams",
    "FleetDynamicsResult",
    "create_fleet_econ_params",
    "fleet_dynamics_step",
    "apply_quota_caps",
    # Indicators
    "FlowAnalysis",
    "EcosystemIndicators",
    "SystemMaturityIndices",
    "flow_analysis",
    "flow_analysis_from_matrix",
    "finn_cycling_index",
    "ewe_total_system_throughput",
    "transfer_efficiency",
    "ecosystem_indicators",
    "ecosystem_indicators_timeseries",
    "system_maturity",
]
