"""Radiotherapy outcome (NTCP/TCP) models evaluated from DVHs.

Model definitions are JSON files in ``cerr/roe/model_parameters`` (:func:`listModels`).
:func:`run` evaluates a model for a plan, with fractionation correction where the model
asks for it; :func:`runFromPredictors` evaluates it from precomputed predictor values. The
model forms are linear, LKB, logistic, Appelt-corrected logistic, Cox proportional hazards,
bi-exponential and lung BED/TCP. See the :doc:`/user_guide/roe` guide.
"""
import copy
import json
import math

import importlib.resources
from scipy.special import erf

from cerr.dvh import *
from cerr.dvh import getDVH, doseHist
from cerr.dataclasses.structure import getMatchingIndex
from cerr.dataclasses.dose import fractionNumCorrect, fractionSizeCorrect


# Supported DVH-metric functions (for dynamic calculation)
DVH_METRICS = {"meanDose": meanDose, "minDose": minDose, "maxDose": maxDose, "Dx": Dx, "Vx": Vx,
               "gEUD": eud, "MOCx":MOCx, "MOHx":MOHx}


# ============================================
# Functional forms
#==============================================
def linearFn(paramDict, doseBinsV, volHistV, hyperParams=None, returnPredictors=False):
    """
    Evaluate linear dosimetric model.

    Args:
          paramDict: Dictionary specifying slope and intercept.
          doseBinsV: Vector of dose bins.
          volHistV:  Vector of volumes corresponding to dose bins.
          returnPredictors: Set to True to also return the predictor values used.

    Returns:
          NTCP using linear model, or (NTCP, predictors) when returnPredictors is True.
    """


    # Get parameters
    intercept = paramDict['intercept']['val']

    sum = 0
    predictorsDict = {}
    # Loop over structures
    for structName, metrics in paramDict['structures'].items():
        for metricName, predictorCalcDict in metrics.items():
            # Use pre-computed value if supplied
            dvhMetric = predictorCalcDict.get('val')
            # Otherwise, compute metrics using optional supplied parameters
            if not isinstance(dvhMetric, (int, float)):
                dvhMetric = DVH_METRICS[metricName](doseBinsV, volHistV, predictorCalcDict['params']) \
                    if 'params' in predictorCalcDict else DVH_METRICS[metricName](doseBinsV, volHistV)
            sum = sum + predictorCalcDict['weight'] * dvhMetric
            predictorsDict[f"{structName} {metricName}"] = dvhMetric

    #Compute NTCP
    ntcp = intercept + sum

    if returnPredictors:
        return ntcp, {**assignType(predictorsDict, 'predictor'),
                      **assignType(hyperParams, 'hyperparameter')}
    return ntcp


def LKBFn(paramDict, doseBinsV, volHistV, hyperParams=None, returnPredictors=False):
    """
    Evaluate LKB model.

    Args:
          paramDict: Dictionary specifying D50, m, and n.
          doseBinsV: Vector of dose bins.
          volHistV:  Vector of volumes corresponding to dose bins.
          returnPredictors: Set to True to also return the predictor values used.

    Returns:
          NTCP using LKB model, or (NTCP, predictors) when returnPredictors is True.
    """


    D50 = paramDict['D50']['val']
    m = paramDict['m']['val']
    predictorName = 'gEUD'

    #Calc. EUD for selected struct/dose
    (structName, metrics), = paramDict['structures'].items()
    predictorCalcDict = metrics[predictorName]
    metric = predictorCalcDict['val']
    if not isinstance(metric, (int, float)):
        equivDose = DVH_METRICS[metric](doseBinsV, volHistV, predictorCalcDict['params'])
    else:
        # Pre-computed gEUD supplied (e.g. via runFromPredictors)
        equivDose = metric
    #Calc. NTCP
    tmpv = (equivDose - D50) / (m * D50)
    ntcp = 0.5 * (1 + erf(tmpv / np.sqrt(2)))

    predictorsDict = {f"{structName} {predictorName}": equivDose}

    if returnPredictors:
        return ntcp, {**assignType(predictorsDict, 'predictor'),
                      **assignType(hyperParams, 'hyperparameter')}
    return ntcp


def logitFn(paramDict, doseBinList, volHistList, hyperParams=None, returnPredictors=False):
    """
    Evaluate logistic dosimetric model.

    Args:
          paramDict: Dictionary specifying predictors and coefficients.
          doseBinList: List of dose bins for input structures.
          volHistList: List of volumes corresponding to dose bins.
          returnPredictors: Set to True to also return the predictor values used.

    Returns:
          NTCP using logistic model, or (NTCP, predictors) when returnPredictors is True.
    """

    def _getParCoeff(paramDict, weightField, doseBinList, volHistList):
        # weightField is the JSON key the coefficient is stored under

        keepParDict = {}

        for genField in paramDict:
            if genField.lower() == 'structures':
                structS = paramDict[genField]
                for structName in structS:
                    strParamS = structS[structName]
                    for parName in strParamS:
                        predictorCalcDict = strParamS[parName]
                        if 'weight' in predictorCalcDict:
                            fullName = f"{structName} {parName}"
                            keepParDict[fullName] = predictorCalcDict
            else:
                predictorCalcDict = paramDict[genField]
                if 'weight' in predictorCalcDict:
                    keepParDict[genField] = predictorCalcDict

        weightList = []
        paramList = []
        nameList = []
        numStr = 0

        for predictorName, predictorCalcDict in keepParDict.items():
            weightList.append(predictorCalcDict[weightField])
            nameList.append(predictorName)

            if isinstance(predictorCalcDict['val'], (int, float)):
                paramList.append(predictorCalcDict['val'])

            else:  # val['val'] is a string referring to a function
                if isinstance(doseBinList, list):  # multi-structure
                    doseBinsV = doseBinList[numStr]
                    volHistV = volHistList[numStr]
                    numStr += 1
                else:
                    doseBinsV = doseBinList
                    volHistV = volHistList

                if isinstance(predictorCalcDict['val'], str):
                    metric = predictorCalcDict['val']
                    if 'params' not in predictorCalcDict:
                        paramList.append(DVH_METRICS[metric](doseBinsV, volHistV))
                    else:
                        # Pass extra parameters (e.g., numFractions, abRatio)
                        metricParams = predictorCalcDict['params']
                        if 'numFractions' in paramDict:
                            metricParams['numFractions'] = {'val': paramDict['numFractions']['val']}
                        if 'abRatio' in paramDict:
                            metricParams['abRatio'] = {'val': paramDict['abRatio']['val']}

                        paramList.append(DVH_METRICS[metric](doseBinsV, volHistV, metricParams))


        return weightList, paramList, nameList

    weight, x, names = _getParCoeff(paramDict, 'weight', doseBinList, volHistList)
    gx = np.sum(np.array(weight) * np.array(x))
    ntcp = 1 / (1 + np.exp(-gx))

    if returnPredictors:
        return ntcp, {**assignType(dict(zip(names, x)), 'predictor'),
                      **assignType(hyperParams, 'hyperparameter')}
    return ntcp


def appeltLogit(paramDict, doseBinList, volHistList, hyperParams=None, returnPredictors=False):
    """
    Evaluate appelt-corrected logistic model.

    Ref: Ane L. Appelt, Ivan R. Vogelius, Katherina P. Farr, Azza A. Khalil & Søren
    M. Bentzen (2014) Towards individualized dose constraints: Adjusting the QUANTEC
    radiation pneumonitis model for clinical risk factors, Acta Oncologica, 53:5, 605-612.

    Args:
          paramDict: Dictionary specifying predictors and associated coefficients.
          doseBinList: List of dose bins.
          volHistList: List of volumes corresponding to dose bins.
          hyperParams: Dictionary of hyperparameters:
                     - 'appeltMod': set to 'Yes' to adjust D50 and gamma50 by the
                     odds ratios of the clinical risk factors.
          returnPredictors: Set to True to also return the predictor values used.

    Returns:
          NTCP using logistic model, following Appelt correction, or
          (NTCP, predictors) when returnPredictors is True.
    """

    def _applyAppeltMod(D50_0, gamma50_0, OR):
        """
        Return modified D50, gamma50, accounting for odds ratios.
        """

        D50Risk = (1 - np.log(OR) / (4 * gamma50_0)) * D50_0
        gamma50Risk = gamma50_0 - np.log(OR) / 4
        return D50Risk, gamma50Risk

    def _getParCoeff(paramDict, weightField, doseBinsV, volHistV):
        keepParS = {}

        for genField, genVal in paramDict.items():
            if genField.lower() == 'structures' and isinstance(genVal, dict):
                for structName, structVal in genVal.items():
                    for parName, predictorCalcDict in structVal.items():
                        if 'OR' in predictorCalcDict:
                            fullName = f"{structName} {parName}"
                            keepParS[fullName] = predictorCalcDict
            elif 'OR' in genVal:
                keepParS[genField] = genVal

        coeffList = []
        paramList = []

        for key, predictorCalcDict in keepParS.items():
            coeffList.append(predictorCalcDict[weightField])

            if isinstance(predictorCalcDict['val'], (int, float)):
                paramList.append(predictorCalcDict['val'])
            else:
                metric = predictorCalcDict['val']
                if 'params' not in predictorCalcDict:
                    paramList.append(DVH_METRICS[metric](doseBinsV, volHistV))
                else:
                    # Copy number of fractions and abRatio
                    metricParams = predictorCalcDict['params']
                    if 'numFractions' in paramDict:
                        metricParams['numFractions'] = {'val': paramDict['numFractions']['val']}
                    if 'abRatio' in paramDict:
                        metricParams['abRatio'] = {'val': paramDict['abRatio']['val']}
                    paramList.append(DVH_METRICS[metric](doseBinsV, volHistV, metricParams))


        return paramList, coeffList, list(keepParS.keys())


    # Handle single and multi-structure inputs
    doseBinsV = doseBinList[0] if isinstance(doseBinList, list) else doseBinList
    volHistV = volHistList[0] if isinstance(volHistList, list) else volHistList

    # Apply Appelt modification
    predictorsDict = {}
    appeltMod = str((hyperParams or {}).get('appeltMod') or '')
    if appeltMod.lower() == 'yes':
            D50_0 = paramDict['D50_0']['val']
            gamma50_0 = paramDict['gamma50_0']['val']

            paramList, orList, nameList = _getParCoeff(paramDict, 'OR', doseBinsV, volHistV)
            orMult = [o for v, o in zip(paramList, orList) if v == 1]
            OR = np.prod(orMult)

            D50, gamma50 = _applyAppeltMod(D50_0, gamma50_0, OR)

            for name, paramVal in zip(nameList, paramList):
                predictorsDict[name] = paramVal
    else:
            # Unmodified dose-response
            D50 = paramDict['D50']['val'] if 'D50' in paramDict else paramDict['D50_0']['val']
            gamma50 = paramDict['gamma50']['val'] if 'gamma50' in paramDict else paramDict['gamma50_0']['val']

    # Compute mean dose if not supplied
    structName = next(iter(paramDict['structures']))
    md = paramDict['structures'][structName]['meanDose'].get('val')
    if not isinstance(md, (int, float)):
        md = meanDose(doseBinsV, volHistV)

    ntcp = 1.0 / (1 + np.exp(4 * gamma50 * (1 - md / D50)))

    predictorsDict[f"{structName} meanDose"] = md

    if returnPredictors:
        return ntcp, {**assignType(predictorsDict, 'predictor'),
                      **assignType(hyperParams, 'hyperparameter')}
    return ntcp


def coxFn(paramDict, doseBinList, volHistList, hyperParams=None, returnPredictors=False):
    """
    Evaluate Cox Proportional Hazards model.

    Args:
          paramDict: Dictionary specifying baseline hazard, predictors and coefficients.
                     Known baseline hazards at fixed follow-up times can be applied
                     by specifying baselineHazard as 'valByTime', keyed by time.
          doseBinList: List of dose bins for input structures.
          volHistList: List of volumes corresponding to dose bins.
          hyperParams: Dictionary of hyperparameters:
                     - 'timeMonths': selects the baseline hazard from 'valByTime'.
                     - 'outputType' [optional]: selects what is returned:
                     'hazard', 'survival', or (default) the actuarial probability.
          returnPredictors: Set to True to also return the predictor values used.

    Returns:
          Actuarial probability or NTCP using Cox model, or the hazard or
          survival probability when 'outputType' asks for it. Returns
          (value, predictors) when returnPredictors is True.
    """

    def _calcHazard(H0, betaV, dkV):
        """ Cox model hazard function """
        return H0 * np.exp(np.sum(np.multiply(betaV, dkV)))

    def _calcPa(H0, betaV, dkV):
        """ Actuarial probability of complication from Cox model """
        return 1 - np.exp(-H0 * np.exp(np.dot(betaV, dkV)))

    def _getParCoeff(paramDict, weightField, doseBinList, volHistList):
        keepParS = {}

        for genField, genVal in paramDict.items():
            if genField.lower() == 'structures' and isinstance(genVal, dict):
                for structName, structVal in genVal.items():
                    for parName, predictorCalcDict in structVal.items():
                        if 'weight' in predictorCalcDict:
                            keepParS[f"{structName} {parName}"] = predictorCalcDict
            elif 'weight' in genVal:
                keepParS[genField] = genVal

            
        par = []
        coeff = []
        nameList = list(keepParS.keys())
        numStr = 0

        for paramName in nameList:
            predictorCalcDict = keepParS[paramName]
            coeff.append(predictorCalcDict[weightField])

            # Determine structure-specific dose/volume
            if isinstance(predictorCalcDict['val'], (int, float)):
                par.append(predictorCalcDict['val'])
            else:
                metric = predictorCalcDict['val']
                if isinstance(doseBinList, list):
                    doseBinsV = doseBinList[numStr]
                    volHistV = volHistList[numStr]
                    numStr += 1
                else:
                    doseBinsV = doseBinList
                    volHistV = volHistList

                if 'params' not in predictorCalcDict:
                    par.append(DVH_METRICS[metric](doseBinsV, volHistV))
                else:
                    metricParams = predictorCalcDict['params']
                    if 'numFractions' in paramDict:
                        metricParams['numFractions'] = {'val': paramDict['numFractions']['val']}
                    if 'abRatio' in paramDict:
                        metricParams['abRatio'] = {'val': paramDict['abRatio']['val']}
                    par.append(DVH_METRICS[metric](doseBinsV, volHistV, metricParams))


        return coeff, par, nameList

    # Baseline hazard tabulated at fixed follow-up times: select the one asked for
    hazardS = paramDict.get('baselineHazard', {})
    if 'valByTime' in hazardS:
        hazardByTime = {float(t): h for t, h in hazardS['valByTime'].items()}
        validTimes = ', '.join(f'{t:g}' for t in sorted(hazardByTime))
        timeVal = (hyperParams or {}).get('timeMonths')
        try:
            timeKey = float(timeVal)
        except (TypeError, ValueError):
            timeKey = None
        if timeKey not in hazardByTime:
            raise ValueError(f"timeMonths must be one of {validTimes}")
        H0val = hazardByTime[timeKey]
        if H0val is None:
            raise ValueError(f"No baseline hazard was provided for timeMonths = {timeVal}")
        paramDict = copy.deepcopy(paramDict)
        paramDict['baselineHazard'] = {'weight': 1, 'val': H0val}

    betaV, xV, nameList = _getParCoeff(paramDict, 'weight', doseBinList, volHistList)

    # Find baseline hazard
    matchIdx = [i for i, p in enumerate(nameList) if p.lower() == 'baselinehazard']
    if not matchIdx:
        raise ValueError("Missing required parameter: baselineHazard")

    idx = matchIdx[0]
    H0 = xV[idx]
    betaV.pop(idx)
    xV.pop(idx)
    nameList.pop(idx)

    outType = str((hyperParams or {}).get('outputType') or '').lower()
    if outType == 'hazard':
        outVal = _calcHazard(H0, np.array(betaV), np.array(xV))
    elif outType == 'survival':
        outVal = 1 - _calcPa(H0, np.array(betaV), np.array(xV))
    else:
        # 'probability' (or unset): actuarial probability
        outVal = _calcPa(H0, np.array(betaV), np.array(xV))

    if returnPredictors:
        return outVal, {**assignType(dict(zip(nameList, xV)), 'predictor'),
                        **assignType(hyperParams, 'hyperparameter')}
    return outVal


def biexpFn(paramDict, doseBinList, volHistList, hyperParams=None, returnPredictors=False):
    """
    Evaluate bi-exponential model.

    Args:
          paramDict: Dictionary specifying clear
          predictors and coefficients.
          doseBinList: List of dose bins for input structures.
          volHistList: List of volumes corresponding to dose bins.
          returnPredictors: Set to True to also return the predictor values used.

    Returns:
          NTCP using biexponential model, or (NTCP, predictors) when returnPredictors is True.
    """

    def _getParCoeff(paramDict, weightField, doseBinList, volHistList):

        keepParDict = {}

        for genField in paramDict:
            if genField.lower() == 'structures':
                structS = paramDict[genField]
                for structName in structS:
                    strParamS = structS[structName]
                    for parName in strParamS:
                        predictorCalcDict = strParamS[parName]
                        if 'weight' in predictorCalcDict:
                            fullName = f"{structName} {parName}"
                            keepParDict[fullName] = predictorCalcDict
            else:
                predictorCalcDict = paramDict[genField]
                if 'weight' in predictorCalcDict:
                    keepParDict[genField] = predictorCalcDict

        weightList = []
        paramList = []
        nameList = []
        numStr = 0

        for predictorName, predictorCalcDict in keepParDict.items():
            weightList.append(predictorCalcDict[weightField])
            nameList.append(predictorName)

            if isinstance(predictorCalcDict['val'], (int, float)):
                paramList.append(predictorCalcDict['val'])

            else:  # val['val'] is a string referring to a function
                if isinstance(doseBinList, list):  # multi-structure
                    doseBinsV = doseBinList[numStr]
                    volHistV = volHistList[numStr]
                    numStr += 1
                else:
                    doseBinsV = doseBinList
                    volHistV = volHistList

                if isinstance(predictorCalcDict['val'], str):
                    metric = predictorCalcDict['val']
                    if 'params' not in predictorCalcDict:
                        paramList.append(DVH_METRICS[metric](doseBinsV, volHistV))
                    else:
                        # Pass extra parameters (e.g., numFractions, abRatio)
                        metricParams = predictorCalcDict['params']
                        if 'numFractions' in paramDict:
                            metricParams['numFractions'] = {'val': paramDict['numFractions']['val']}
                        if 'abRatio' in paramDict:
                            metricParams['abRatio'] = {'val': paramDict['abRatio']['val']}

                        paramList.append(DVH_METRICS[metric](doseBinsV, volHistV, metricParams))


        return weightList, paramList, nameList

    weights, predictors, names = _getParCoeff(paramDict, 'weight', doseBinList, volHistList)
    ntcp = 0.5 * (np.exp(-weights[0] * predictors[0]) + np.exp(-weights[1] * predictors[1]))

    if returnPredictors:
        return ntcp, {**assignType(dict(zip(names, predictors)), 'predictor'),
                      **assignType(hyperParams, 'hyperparameter')}
    return ntcp


def lungBED(paramDict, doseBinsV, volHistV, hyperParams=None, returnPredictors=False):
    """
    Function to compute lung BED.
    Ref. Comparison Between Mechanistic Radiobiological Modeling vs. Fowler BED Equation in Evaluating
    Lung Cancer Radiotherapy Outcome for a Broad Range of Fractionation, J Jeong et al., AAPM 2017.

    Args:
          paramDict: Dictionary specifying D50, m, and n.
          doseBinsV: Vector of dose bins.
          volHistV:  Vector of volumes corresponding to dose bins.
          returnPredictors: Set to True to also return the predictor values used.

    Returns:
          Lung BED, or (BED, predictors) when returnPredictors is True.
    """
    paramList = list(paramDict.keys())
    Tk = paramDict['Tk']['val'] #Kick-off time for repopulation (days)
    Tp = paramDict['Tp']['val'] #Potential tumor doubling time(days)

    alpha = paramDict['alpha']['val']
    abRatio = float(paramDict['abRatio']['val'])
    d = float(paramDict['frxSize']['val'])
    n = float(paramDict['numFractions']['val'])

    if 'treatmentDays' in paramList:
        txDaysV = paramDict['treatmentDays']['val']
        if isinstance(txDaysV, str):
            try:
                txDaysV = list(map(int, txDaysV.split()))
            except ValueError:
                scheduleType = paramDict['treatmentDays']['params']['scheduleType']
                txDaysV = eval(txDaysV)(int(n), scheduleType)
        T = txDaysV[-1]
    else:
        #Default: Compute length of treatment assuming one fraction every weekday with weekend breaks.
        T = getTreatmentSchedule(int(n), 'weekday')[-1]

    #Compute BED
    bed = n * d * (1 + d/abRatio)
    if T > Tk:
        bed = bed - math.log(2) * (T - Tk) / (alpha * Tp)

    predictorsDict = {'frxSize': d, 'numFractions': n}

    if returnPredictors:
        return bed, {**assignType(predictorsDict, 'predictor'),
                     **assignType(hyperParams, 'hyperparameter')}
    return bed


def lungTCP(paramDict, doseBinsV, volHistV, hyperParams=None, returnPredictors=False):
    """
    Function to compute lung TCP.
    Ref. Jeong J. et al. Modeling the cellular response of lung cancer to radiation therapy for a
    broad range of fractionation schedules. Clin. Cancer Res. 2017; 23: pp. 5469-5479.

    Args:
          paramDict: Dictionary specifying D50, m, and n.
          doseBinsV: Vector of dose bins.
          volHistV:  Vector of volumes corresponding to dose bins.
          returnPredictors: Not supported; this model's parameters are fixed in
              the function body rather than read from the model file.

    Returns:
          Lung TCP.
    """
    if returnPredictors:
        raise NotImplementedError("lungTCP does not report predictors: its parameters are "
                                  "fixed in the function body, not read from the model file.")

    # Predefined settings
    alphaPOri = 0.305
    aOverB = 2.8
    oerI = 1.7
    rhoT = 10 ** 6
    vTRef = 3e4
    fS = 0.01
    tC = 2
    fPProIn = 0.5
    htLoss = 2
    kM = 0.3
    htLys = 3
    oerH = 1.37
    FPCyc = np.array([0.56, 0.24, 0.2])
    alphaRatioPCyc = np.array([2, 3])

    dT = 15
    clfIn = 0.92
    gfIn = 0.25

    betaPOri = alphaPOri / aOverB

    # %% EQD2 estimation for each cohort
    vT = 3e4
    alphaP = alphaPOri
    betaP = betaPOri
    nT = rhoT * vT
    nTRef = rhoT * vTRef
    deltaT = dT / (60 * 24)  # dt in days
    tStart = 0

    # Compartment sizes
    compSize = np.zeros(3)
    compSizeRef = np.zeros(3)

    clf = clfIn
    gf = gfIn

    # Initial distribution
    fPPro = fPProIn

    compSize[0] = gf / fPPro * nT
    compSize[1] = (1 - gf * (1 / fPProIn + clf * htLoss / tC)) * nT
    compSize[2] = clf * gf * htLoss / tC * nT

    compSizeRef[0] = gf / fPPro * nTRef
    compSizeRef[1] = (1 - gf * (1 / fPProIn + clf * htLoss / tC)) * nTRef
    compSizeRef[2] = clf * gf * htLoss / tC * nTRef

    # Get model parameters
    TD50 = paramDict['TD50']['val']
    gamma50 = paramDict['gamma50']['val']
    TCPUpperBound = paramDict['TCPlimit']['val']

    # Get fractionation schedule
    fxIn = paramDict['frxSize']['val']
    nFrx = paramDict['numFractions']['val']

    # Get treatment days
    scheduleIn = paramDict['treatmentSchedule']['val']
    if 'scheduleType' in paramDict['treatmentSchedule']:
        scheduleType = paramDict['treatmentSchedule']['scheduleType']
    else:
        scheduleType = 'weekday'

    # Check for numeric input
    scheduleV = []
    if isinstance(scheduleIn, str):
        try:
            scheduleV = list(map(int, scheduleIn.split()))
        except:
            scheduleV = []
    else:
            scheduleV = scheduleIn
    if scheduleV == []:
        scheduleV = getTreatmentSchedule(nFrx, scheduleType)

    #-----------------------------
    # Loop over doses
    # ----------------------------
    eqd2 = None
    for d in [fxIn]:
        treatDay = scheduleV

        # Solve root for alphaS
        def f(alphaS):
            return (
                    FPCyc[0] * np.exp(-alphaRatioPCyc[0] * alphaS * 2 - alphaRatioPCyc[0] * (alphaS / aOverB) * 4)
                    + FPCyc[1] * np.exp(-alphaS * 2 - (alphaS / aOverB) * 4)
                    + FPCyc[2] * np.exp(-alphaRatioPCyc[1] * alphaS * 2 - alphaRatioPCyc[1] * (alphaS / aOverB) * 4)
                    - np.exp(-alphaP * 2 - (alphaP / aOverB) * 4)
            )

        alphaS = 0.3
        grid = 0.1
        preF = f(alphaS)
        while abs(f(alphaS)) >= np.finfo(float).eps:
            if preF * f(alphaS) < 0:
                grid *= 0.1
            preF = f(alphaS)
            if f(alphaS) > 0:
                alphaS += grid
            else:
                alphaS -= grid

        alphaPCyc = np.zeros(3)
        alphaPCyc[1] = alphaS
        alphaPCyc[0] = alphaPCyc[1] * alphaRatioPCyc[0]
        alphaPCyc[2] = alphaPCyc[1] * alphaRatioPCyc[1]

        # Effective alpha, beta
        SuP = (
                FPCyc[0] * np.exp(-alphaPCyc[0] * d - (alphaPCyc[0] / aOverB) * d ** 2)
                + FPCyc[1] * np.exp(-alphaPCyc[1] * d - (alphaPCyc[1] / aOverB) * d ** 2)
                + FPCyc[2] * np.exp(-alphaPCyc[2] * d - (alphaPCyc[2] / aOverB) * d ** 2)
        )
        alphaPEff = -np.log(SuP) / (d * (1 + (d / aOverB)))
        betaPEff = alphaPEff / aOverB

        SuI2gy = np.exp(-alphaP / oerI * 2 - (alphaP / aOverB) / (oerI ** 2) * 2 ** 2)
        oerIG1 = (-(alphaPCyc[0] * 2) - np.sqrt(
            (alphaPCyc[0] * 2) ** 2 - 4 * np.log(SuI2gy) * (alphaPCyc[0] / aOverB) * 2 ** 2)) / (2 * np.log(SuI2gy))

        SuH2gy = np.exp(-alphaP / oerH * 2 - (alphaP / aOverB) / (oerH ** 2) * 2 ** 2)
        oerHG1 = (-(alphaPCyc[0] * 2) - np.sqrt(
            (alphaPCyc[0] * 2) ** 2 - 4 * np.log(SuH2gy) * (alphaPCyc[0] / aOverB) * 2 ** 2)) / (2 * np.log(SuH2gy))

        alphaI = alphaPCyc[0] / oerIG1
        betaI = (alphaPCyc[0] / aOverB) / (oerIG1 ** 2)
        alphaH = alphaPCyc[0] / oerHG1
        betaH = (alphaPCyc[0] / aOverB) / (oerHG1 ** 2)

        alphaP = alphaPEff
        betaP = betaPEff

        # --- SBRT schedule simulation ---
        fPPro = fPProIn
        cellDist = np.zeros(7)
        cellDist[0] = compSize[0]
        cellDist[2] = compSize[1]
        cellDist[4] = compSize[2]

        t = 0
        j = 0
        cumCellDistSbrt = []

        while t < tStart + (max(treatDay) - 1) + deltaT / 2:
            # Change in fPPro
            fPPro = 1 - 0.5 * (cellDist[0] + cellDist[1]) / compSize[0]

            # RT fraction
            if (t > (tStart + (treatDay[j] - 1) - deltaT / 2)) and (t < (tStart + (treatDay[j] - 1) + deltaT / 2)):
                cellDist[1] += cellDist[0] * (1 - np.exp(-alphaP * d - betaP * d ** 2))
                cellDist[0] *= np.exp(-alphaP * d - betaP * d ** 2)
                cellDist[3] += cellDist[2] * (1 - np.exp(-alphaI * d - betaI * d ** 2))
                cellDist[2] *= np.exp(-alphaI * d - betaI * d ** 2)
                cellDist[5] += cellDist[4] * (1 - np.exp(-alphaH * d - betaH * d ** 2))
                cellDist[4] *= np.exp(-alphaH * d - betaH * d ** 2)
                j += 1

            # Proliferation & death
            cellDist[0] *= (2) ** (fPPro * deltaT / tC)
            hPre = cellDist[4] + cellDist[5]
            cellDist[4] *= (0.5) ** (deltaT / htLoss)
            cellDist[5] *= (0.5) ** (deltaT / htLoss)
            pDPre = cellDist[1]
            cellDist[1] *= (2) ** (fPPro * (2 * kM - 1) * deltaT / tC)

            md = pDPre - cellDist[1] + (hPre - cellDist[4] - cellDist[5])
            cellDist[6] += md
            cellDist[6] *= (0.5) ** (deltaT / htLys)

            # Recompartmentalization
            if cellDist[0] + cellDist[1] >= compSize[0]:
                pEx = (cellDist[0] + cellDist[1]) - compSize[0]
                pRatio = cellDist[0] / (cellDist[0] + cellDist[1])
                cellDist[0] = compSize[0] * pRatio
                cellDist[1] = compSize[0] * (1 - pRatio)
                cellDist[2] += pEx * pRatio
                cellDist[3] += pEx * (1 - pRatio)
            else:
                if cellDist[2] + cellDist[3] > 0:
                    if cellDist[2] + cellDist[3] > compSize[0] - (cellDist[0] + cellDist[1]):
                        pDef = compSize[0] - (cellDist[0] + cellDist[1])
                        iRatio = cellDist[2] / (cellDist[2] + cellDist[3])
                        cellDist[0] += pDef * iRatio
                        cellDist[1] += pDef * (1 - iRatio)
                        cellDist[2] -= pDef * iRatio
                        cellDist[3] -= pDef * (1 - iRatio)
                    else:
                        cellDist[0] += cellDist[2]
                        cellDist[1] += cellDist[3]
                        cellDist[2] = 0
                        cellDist[3] = 0
                        if cellDist[4] + cellDist[5] > 0:
                            if cellDist[4] + cellDist[5] > compSize[0] - (cellDist[0] + cellDist[1]):
                                pDef = compSize[0] - (cellDist[0] + cellDist[1])
                                hRatio = cellDist[4] / (cellDist[4] + cellDist[5])
                                cellDist[0] += pDef * hRatio
                                cellDist[1] += pDef * (1 - hRatio)
                                cellDist[4] -= pDef * hRatio
                                cellDist[5] -= pDef * (1 - hRatio)
                            else:
                                cellDist[0] += cellDist[4]
                                cellDist[1] += cellDist[5]
                                cellDist[4] = 0
                                cellDist[5] = 0

            if cellDist[2] + cellDist[3] >= compSize[1]:
                iEx = (cellDist[2] + cellDist[3]) - compSize[1]
                iRatio = cellDist[2] / (cellDist[2] + cellDist[3])
                cellDist[2] = compSize[1] * iRatio
                cellDist[3] = compSize[1] * (1 - iRatio)
                cellDist[4] += iEx * iRatio
                cellDist[5] += iEx * (1 - iRatio)
            else:
                if cellDist[4] + cellDist[5] > 0:
                    if cellDist[4] + cellDist[5] > compSize[1] - (cellDist[2] + cellDist[3]):
                        iDef = compSize[1] - (cellDist[2] + cellDist[3])
                        hRatio = cellDist[4] / (cellDist[4] + cellDist[5])
                        cellDist[2] += iDef * hRatio
                        cellDist[3] += iDef * (1 - hRatio)
                        cellDist[4] -= iDef * hRatio
                        cellDist[5] -= iDef * (1 - hRatio)
                    else:
                        cellDist[2] += cellDist[4]
                        cellDist[3] += cellDist[5]
                        cellDist[4] = 0
                        cellDist[5] = 0

            # step
            t += deltaT
            cumCellDistSbrt.append(cellDist.copy())
            # --- End SBRT loop ---

        sSbrt = cellDist[0] + cellDist[2] + cellDist[4]

        # --- EQD2 calculation loop ---
        dEqd2 = 2
        alphaP = alphaPOri
        betaP = betaPOri
        alphaI = alphaPOri / oerI
        betaI = betaPOri / (oerI ** 2)
        alphaH = alphaPOri / oerH
        betaH = betaPOri / (oerH ** 2)

        fPPro = fPProIn
        cellDist = np.zeros(7)
        cellDist[0] = compSizeRef[0]
        cellDist[2] = compSizeRef[1]
        cellDist[4] = compSizeRef[2]

        t = 0
        j = 0
        addTime = 0
        cumCellDist = []

        sEqd2 = 0
        eqd2 = 0
        sEqd2Pre = 0
        eqd2Pre = 0

        while (cellDist[0] + cellDist[2] + cellDist[4]) > sSbrt:
            fPPro = 1 - 0.5 * (cellDist[0] + cellDist[1]) / compSize[0]

            if (t > (tStart + j + addTime - deltaT / 2)) and (t < (tStart + j + addTime + deltaT / 2)):
                cellDist[1] += cellDist[0] * (1 - np.exp(-alphaP * dEqd2 - betaP * dEqd2 ** 2))
                cellDist[0] *= np.exp(-alphaP * dEqd2 - betaP * dEqd2 ** 2)
                cellDist[3] += cellDist[2] * (1 - np.exp(-alphaI * dEqd2 - betaI * dEqd2 ** 2))
                cellDist[2] *= np.exp(-alphaI * dEqd2 - betaI * dEqd2 ** 2)
                cellDist[5] += cellDist[4] * (1 - np.exp(-alphaH * dEqd2 - betaH * dEqd2 ** 2))
                cellDist[4] *= np.exp(-alphaH * dEqd2 - betaH * dEqd2 ** 2)

                j += 1
                if j % 5 == 0:
                    addTime += 2

            cellDist[0] *= (2) ** (fPPro * deltaT / tC)
            hPre = cellDist[4] + cellDist[5]
            cellDist[4] *= (0.5) ** (deltaT / htLoss)
            cellDist[5] *= (0.5) ** (deltaT / htLoss)
            pDPre = cellDist[1]
            cellDist[1] *= (2) ** (fPPro * (2 * kM - 1) * deltaT / tC)

            md = pDPre - cellDist[1] + (hPre - cellDist[4] - cellDist[5])
            cellDist[6] += md
            cellDist[6] *= (0.5) ** (deltaT / htLys)

            # same recompt. as above
            if cellDist[0] + cellDist[1] >= compSize[0]:
                pEx = (cellDist[0] + cellDist[1]) - compSize[0]
                pRatio = cellDist[0] / (cellDist[0] + cellDist[1])
                cellDist[0] = compSize[0] * pRatio
                cellDist[1] = compSize[0] * (1 - pRatio)
                cellDist[2] += pEx * pRatio
                cellDist[3] += pEx * (1 - pRatio)
            else:
                if cellDist[2] + cellDist[3] > 0:
                    if cellDist[2] + cellDist[3] > compSize[0] - (cellDist[0] + cellDist[1]):
                        pDef = compSize[0] - (cellDist[0] + cellDist[1])
                        iRatio = cellDist[2] / (cellDist[2] + cellDist[3])
                        cellDist[0] += pDef * iRatio
                        cellDist[1] += pDef * (1 - iRatio)
                        cellDist[2] -= pDef * iRatio
                        cellDist[3] -= pDef * (1 - iRatio)
                    else:
                        cellDist[0] += cellDist[2]
                        cellDist[1] += cellDist[3]
                        cellDist[2] = 0
                        cellDist[3] = 0
                        if cellDist[4] + cellDist[5] > 0:
                            if cellDist[4] + cellDist[5] > compSize[0] - (cellDist[0] + cellDist[1]):
                                pDef = compSize[0] - (cellDist[0] + cellDist[1])
                                hRatio = cellDist[4] / (cellDist[4] + cellDist[5])
                                cellDist[0] += pDef * hRatio
                                cellDist[1] += pDef * (1 - hRatio)
                                cellDist[4] -= pDef * hRatio
                                cellDist[5] -= pDef * (1 - hRatio)
                            else:
                                cellDist[0] += cellDist[4]
                                cellDist[1] += cellDist[5]
                                cellDist[4] = 0
                                cellDist[5] = 0

            if cellDist[2] + cellDist[3] >= compSize[1]:
                iEx = (cellDist[2] + cellDist[3]) - compSize[1]
                iRatio = cellDist[2] / (cellDist[2] + cellDist[3])
                cellDist[2] = compSize[1] * iRatio
                cellDist[3] = compSize[1] * (1 - iRatio)
                cellDist[4] += iEx * iRatio
                cellDist[5] += iEx * (1 - iRatio)
            else:
                if cellDist[4] + cellDist[5] > 0:
                    if cellDist[4] + cellDist[5] > compSize[1] - (cellDist[2] + cellDist[3]):
                        iDef = compSize[1] - (cellDist[2] + cellDist[3])
                        hRatio = cellDist[4] / (cellDist[4] + cellDist[5])
                        cellDist[2] += iDef * hRatio
                        cellDist[3] += iDef * (1 - hRatio)
                        cellDist[4] -= iDef * hRatio
                        cellDist[5] -= iDef * (1 - hRatio)
                    else:
                        cellDist[2] += cellDist[4]
                        cellDist[3] += cellDist[5]
                        cellDist[4] = 0
                        cellDist[5] = 0

            # step
            t += deltaT
            cumCellDist.append(cellDist.copy())

            sEqd2Pre = sEqd2
            eqd2Pre = eqd2
            sEqd2 = cellDist[0] + cellDist[2] + cellDist[4]
            eqd2 = j * dEqd2 #accumulated 2 Gy-equivalent dose;
            # --- End EQD2 loop ---

        # Interpolate the dose at which the 2 Gy/fx survivor count crosses the SBRT count.
        eqd2 = eqd2Pre + (eqd2 - eqd2Pre) / (sEqd2Pre - sEqd2) * (sEqd2Pre - sSbrt)

    # Compute TCP
    TCP = TCPUpperBound / (1 + (TD50 / eqd2) ** (4 * gamma50))

    return TCP

#===========================================
# Helper functions
#===========================================
def getTreatmentSchedule(nFrx, scheduleType):
    """Return RT treatment days for a given no. of fractions and schedule type.

    Args:
          nFrx: No. of fractions
          scheduleType: Supported values: 'weekday' ,'primershot','primershotopt'.

    Returns:
          Treatment days
    """

    if scheduleType.lower() == 'weekday':
        # Fraction every weekday with weekend breaks
        nWeeks = int(nFrx // 5)
        treatmentDays = np.array([])
        for week in range(nWeeks):
            treatmentDays = np.append(treatmentDays, 7 * week + np.arange(1, 6))

        remDays = nFrx % 5
        treatmentDays = np.append(treatmentDays, 7 * nWeeks + np.arange(1, remDays+1))

    elif scheduleType.lower() == 'primershot':
        #One initial fraction (termed a "primer shot") followed by a
        #2-week gap for full reoxygenation, with remaining fractions
        #delivered daily

        boost = 1
        remDays = 14 + getTreatmentSchedule(nFrx-1,'weekday')
        treatmentDays = np.append(boost,remDays)

    elif scheduleType.lower() == 'primershotopt':
        frxV = [15, 10, 8, 5] #4Gyx15, 7Gyx10, 7.5Gyx8, 10Gyx5
        optList = [[1, 5, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25],\
                   [1, 14, 15, 16, 17, 18, 19, 20, 21, 22],\
                   [1, 13, 14, 15, 16, 17, 18, 19],\
                   [1, 13, 14, 15, 16]]
        matchIdxV = frxV.index(nFrx)
        treatmentDays = optList[matchIdxV]
        treatmentDays = np.array(treatmentDays)

    else:
        raise ValueError('Invalid scheduleType ' + scheduleType)
    
    return treatmentDays


def getModelDir():
    """Get path to ROE directory with model parameters.

    Returns:
        modelPath (pathlib.Path): Path to ROE directory with model parameters.
"""
    modelPath = importlib.resources.files("cerr.roe") / "model_parameters"
    return modelPath


def listModels():
    """
    List all available dosimetric models.

    Returns:
        List of model names.

    Example:
        ::

            from cerr.roe import dosimetric_models as roe

            print(roe.listModels()[:2])
            # ['Bronchial stenosis (cox)', 'Bronchial stenosis (logistic)']

    """
    return sorted(p.stem for p in getModelDir().glob("*.json"))


def mapModelToFile(modelName):
    """
    Accept a model name and return path to JSON parameter file.
    Args:
        modelName (str) : Name of dosimetric model.
    """

    # Treat as a model name
    candidates = list(getModelDir().glob(f"{modelName}.json"))
    if not candidates:
        available = listModels()
        raise ValueError(
            f"Unknown model name {modelName!r}. "
            f"Built-in models available:\n  " + "\n  ".join(available)
        )
    return str(candidates[0])


def checkMissingPredictors(paramDict):
    """Raise if any predictor has no value (val is None).
    Args:
        paramDict (dict): Model parameters, possibly with a 'structures' sub-dict of
            per-structure parameters.
    """
    missing = []
    for name, entry in paramDict.items():
        if name.lower() == 'structures':
            if isinstance(entry, dict):
                for structName, structParams in entry.items():
                    for parName, parEntry in structParams.items():
                        if isinstance(parEntry, dict) and 'val' in parEntry and parEntry['val'] is None:
                            missing.append(f"{structName} {parName}")
        elif isinstance(entry, dict) and 'val' in entry and entry['val'] is None:
            missing.append(name)
    if missing:
        raise ValueError("No value supplied for predictor(s): " + ", ".join(missing))


def checkMissingHyperParams(model, hyperParams=None):
    """
    Raise if a hyperparameter is missing or invalid.
    Hyperparameters are not read from the model file; they must be passed by the caller.

    Args:
          model (dict): Model dictionary, which may carry a 'hyperParameters' block.
          hyperParams (dict): {name: value} supplied by the caller.
    """
    declared = model.get('hyperParameters', {})
    missing = sorted(set(declared) - set(hyperParams or {}))
    if missing:
        raise ValueError("No value supplied for hyperparameter(s): " + ", ".join(missing))

    undeclared = sorted(set(hyperParams or {}) - set(declared))
    if undeclared:
        raise ValueError("Model declares no hyperparameter(s): " + ", ".join(undeclared))

    # Reject values the model file does not list
    for name, val in (hyperParams or {}).items():
        allowed = declared.get(name, {}).get('desc')
        if allowed is not None and val not in allowed.values():
            allowedStr = ', '.join(f'{v}' for v in allowed.values())
            raise ValueError(f"{name} must be one of {allowedStr}, got {val!r}")


def flattenValues(valDict):
    """
    Flatten {name: {'value': x, 'type': t}} to {name: x}, leaving plain values alone.
    Lets the dictionary returned by returnPredictors be passed straight back in.

    Args:
          valDict (dict): {name: value} or {name: {'value': x, ...}}.

    Returns:
          Dictionary of values, keyed by name.
    """
    return {name: val['value'] if isinstance(val, dict) and 'value' in val else val
            for name, val in (valDict or {}).items()}


def assignType(valDict, label):
    """
    Tag a set of values with their type for the returnPredictors output.

    Args:
          valDict (dict): {name: value}.
          label (str): Type to assign, 'predictor' or 'hyperparameter'.

    Returns:
          {name: {'value': x, 'type': label}}
    """
    return {name: {'value': val, 'type': label} for name, val in (valDict or {}).items()}


#=================================================
# Run models
#=================================================
def getCorrectedDVbins(modelFile, doseNum, planC, fSizeIn=None, fNumIn=None, binWidth=0.05, mode=None):
    """
    Returns corrected dose bins and associated vol. histograms for structures involved.

    Args:
        modelFile: Path to JSON file describing model parameters, or a
            dictionary of model parameters.
        doseNum: Index of dose in planC.
        planC: Plan container object.
        fSizeIn: Fraction size of input plan.
        fNumIn: Fraction number of input plan.
        binWidth (float): Bin width for DVH calculation. Default: 0.05.
        mode: Set to 'test' for unit tests using single-voxel structures.

    Returns:
        Model-based NTCP.
    """

    # Read input model parameters
    optFields = ['numFractions','frxSize','abRatio']
    if isinstance(modelFile, dict):
        model = modelFile
        dictFields = list(model.keys())
    else:
        with open(modelFile, 'r') as f:
            model = json.load(f)
            dictFields = list(model.keys())

    # Copy fractionation correction settings to parameter dictionary
    paramDict = model['parameters']
    for field in optFields:
        if field in dictFields:
            paramDict[field] = {'val': model[field]}


    # Calc. corrected D-V bins
    fsizeCorr = False
    fnumCorr = False
    if 'fractionCorrect' in dictFields and model['fractionCorrect'].lower() == 'yes':
        # Identify correciton type
        if model['correctionType'].lower() == 'frxsize':
            fsizeCorr = True
            stdFsize = model['stdFractionSize']
            inputFrxsize = fSizeIn
        elif model['correctionType'].lower() == 'frxnum':
            fnumCorr = True
            stdFrxNum = model['stdNumFractions']
            inputFrxNum = fNumIn
        abRatio = float(model['abRatio'])

    # Identify structures involved
    modelStructs = model['parameters']['structures']
    if isinstance(modelStructs, dict):
        structureList = list(modelStructs.keys())
    elif isinstance(modelStructs, str):
        structureList = [modelStructs]
    elif isinstance(modelStructs, list):
        structureList = modelStructs
    availStructList = [cerrStr.structureName for cerrStr in planC.structure]

    # Loop over structures
    doseBinList = []
    volHistList = []
    for struct in structureList:
        # Extract DVH
        structNumV = getMatchingIndex(struct, availStructList, matchCriteria='exact')
        dosesV, volsV, __ = getDVH(structNumV[0], doseNum, planC)
        doseBinsV, volHistV = doseHist(dosesV, volsV, binWidth)

        # Fractionation correction
        if mode == 'test':
            # Single-voxel structure
            if fsizeCorr:
                corrDoseBinsV = fractionSizeCorrect(dosesV, stdFsize, abRatio, planC, inputFrxsize)
            elif fnumCorr:
                corrDoseBinsV = fractionNumCorrect(dosesV, stdFrxNum, abRatio, planC, inputFrxNum)
            else:
                corrDoseBinsV = dosesV
            volHistV = volsV
        else:
            if fsizeCorr:
                corrDoseBinsV = fractionSizeCorrect(doseBinsV, stdFsize, abRatio, planC, inputFrxsize)
            elif fnumCorr:
                corrDoseBinsV = fractionNumCorrect(doseBinsV, stdFrxNum, abRatio, planC, inputFrxNum)
            else:
                corrDoseBinsV = doseBinsV

        doseBinList.append(corrDoseBinsV)
        volHistList.append(volHistV)

    return doseBinList, volHistList, model


def run(modelFile, doseNum, planC, fSizeIn=None, fNumIn=None, binWidth=0.05, mode=None,
        hyperParams=None, returnPredictors=False):
    """Evaluate a dosimetric model, including fractionation correction where applicable.

    Args:
          modelFile (str or dict): Model name accepted by mapModelToFile (or)
                                   path to JSON file describing model parameters (or)
                                   dictionary of model parameters.
          doseNum (int): Index of dose in planC.
          planC (cerr.plan_container.PlanC): Plan container object.
          fSizeIn (float): Fraction size of input plan.
          fNumIn (int): Fraction no. of input plan.
          binWidth (float): Bin width for DVH calculation. Default:0.05.
          mode: Set to 'test' for unit tests using single-voxel structures.
          hyperParams (dict): {name: value} for every hyperparameter the model
                                   declares (e.g. {'timeMonths': 24, 'outputType': 'survival'}).
                                   Forwarded as given; the model file's 'hyperParameters'
                                   block supplies no defaults. Values may also be given as
                                   {'value': x}, as returnPredictors reports them.
          returnPredictors (bool): Set to True to also return the values the model was
                                   evaluated with, as
                                   {name: {'value': x, 'type': 'predictor' | 'hyperparameter'}}.
                                   Not supported by lungTCP.

    Returns:
        Model-based NTCP, or (NTCP, predictors) when returnPredictors is True.

    Example:
        Evaluate a built-in model on a plan given in 1.8 Gy fractions. The plan must contain
        a structure named as in the model file (here ``Rectum``)::

            from cerr.roe import dosimetric_models as roe

            ntcp = roe.run('Rectal bleeding (grade 2+)', doseNum, planC, fSizeIn=1.8)

            # Map a model structure to a differently named structure and set a
            # clinical predictor by editing the model dictionary
            import json
            with open(roe.mapModelToFile('Esophagitis (Huang)')) as f:
                model = json.load(f)
            structs = model['parameters']['structures']
            model['parameters']['structures'] = {'ESOPHAGUS_1': structs['Esophagus']}
            model['parameters']['concurrentChemo']['val'] = 1
            ntcp = roe.run(model, doseNum, planC, fNumIn=30)

    """

    # Read model parameters
    if isinstance(modelFile, str) and '.json' not in modelFile:
        modelFile = mapModelToFile(modelFile)

    if isinstance(modelFile, dict):
        model = copy.deepcopy(modelFile)
    else:
        with open(modelFile, 'r') as f:
            model = json.load(f)

    # Check for missing inputs
    hyperParamS = flattenValues(hyperParams)
    checkMissingPredictors(model['parameters'])
    checkMissingHyperParams(model, hyperParamS)

    # Get corrected dose bins and associated volumes for structures involved
    doseBinList, volHistList, model = getCorrectedDVbins(model, doseNum, planC,
                                                           fSizeIn=fSizeIn, fNumIn=fNumIn,
                                                           binWidth=binWidth, mode=mode)

    # Evaluate model
    modelFn = model['function']
    paramDict = model['parameters']
    if returnPredictors:
        ntcp, predictorsDict = eval(modelFn)(paramDict, doseBinList, volHistList,
                                             hyperParams=hyperParamS, returnPredictors=True)
        return ntcp, predictorsDict
    ntcp = eval(modelFn)(paramDict, doseBinList, volHistList, hyperParams=hyperParamS)

    return ntcp


def runFromPredictors(modelFile, predictors, hyperParams=None, returnPredictors=False):
    """Evaluate a dosimetric model from precomputed predictor values.

    Args:
        modelFile (str or dict): model name, JSON path, or parameter dict.
        predictors (dict): {predictorName: value}.
            Dose metrics are named "<structure> <metric>" (e.g. "Esophagus meanDose") and must already be
            fractionation-corrected if the model requires it.
            Patient predictors use their parameter name (e.g. "concurrentChemo").
        hyperParams (dict): {name: value} for every hyperparameter the model declares
            (e.g. {'timeMonths': 24, 'outputType': 'survival'}). Forwarded as given;
            the model file's 'hyperParameters' block supplies no defaults.
        returnPredictors (bool): Set to True to also return the values the model was
            evaluated with, as
            {name: {'value': x, 'type': 'predictor' | 'hyperparameter'}}. Not
            supported by lungTCP.

    Returns:
        Model-based NTCP, or (NTCP, predictors) when returnPredictors is True.

    Example:
        ::

            from cerr.roe import dosimetric_models as roe

            ntcp = roe.runFromPredictors('Esophagitis (Huang)',
                                         {'Esophagus meanDose': 30.0, 'concurrentChemo': 1})
            print(round(ntcp, 4))
            # 0.6068

    """
    if isinstance(modelFile, str) and '.json' not in modelFile:
        modelFile = mapModelToFile(modelFile)
    if isinstance(modelFile, dict):
        model = copy.deepcopy(modelFile)
    else:
        with open(modelFile, 'r') as f:
            model = json.load(f)

    # List of expected predictors (DVH metrics and patient clinical factors)
    paramDict = model['parameters']
    expected = {}
    for structName, structParams in paramDict['structures'].items():
        for paramName, paramVal in structParams.items():
            expected[f"{structName} {paramName}"] = paramVal
    for name, entry in paramDict.items():
        if name != 'structures' and isinstance(entry, dict) and 'val' in entry and entry['val'] is None:
            expected[name] = entry

    # Identify missing predictors if any
    missing = sorted(set(expected) - set(predictors))
    if missing:
        raise ValueError(f"Missing predictor(s): {missing}.")

    # Calc. NTCP
    hyperParamS = flattenValues(hyperParams)
    checkMissingHyperParams(model, hyperParamS)
    predictorVals = flattenValues(predictors)
    for name, entry in expected.items():
        entry['val'] = float(predictorVals[name])
    if returnPredictors:
        return eval(model['function'])(paramDict, None, None, hyperParams=hyperParamS,
                                       returnPredictors=True)
    ntcp = eval(model['function'])(paramDict, None, None, hyperParams=hyperParamS)

    return ntcp