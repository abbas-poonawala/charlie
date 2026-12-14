/*
 * KeepTrack-compatible, single-satellite tracker for Three.js.
 *
 * Load Three.js and satellite.js before this file.  TLE propagation produces
 * TEME vectors (the native SGP4 frame).  KeepTrack labels this practical
 * satellite.js-compatible frame "ECI" in its render pipeline.
 */
(function attachKeepTrackSatelliteTracker(global) {
  'use strict';

  const EARTH_RADIUS_KM = 6371;
  const EARTH_OBLIQUITY_DEG = 23.438480461241912;
  const KEEPTRACK_CAMERA_DEFAULTS = Object.freeze({
    earthFovRadians: 0.6,
    selectedSatelliteFovRadians: 0.34,
    earthZoom: 0.4085,
  });
  const MINUTES_PER_DAY = 1440;
  const UNIX_EPOCH_JD = 2440587.5;

  const isFiniteVector = (v) => v && Number.isFinite(v.x) && Number.isFinite(v.y) && Number.isFinite(v.z);
  const toPlainVector = (v) => ({ x: v.x, y: v.y, z: v.z });
  const julianDate = (date) => date.getTime() / 86400000 + UNIX_EPOCH_JD;
  const dateFromJulianDate = (jd) => new Date((jd - UNIX_EPOCH_JD) * 86400000);
  const asAbortError = () => new DOMException('Superseded by a newer NORAD selection.', 'AbortError');

  /**
   * KeepTrack's ECI -> ECEF transform (also used by satellite.js):
   *
   *  x = xECI cos(GMST) + yECI sin(GMST)
   *  y =-xECI sin(GMST) + yECI cos(GMST)
   *  z = zECI
   */
  function eciToEcef(eci, gmst) {
    const cosGmst = Math.cos(gmst);
    const sinGmst = Math.sin(gmst);

    return {
      x: eci.x * cosGmst + eci.y * sinGmst,
      y: -eci.x * sinGmst + eci.y * cosGmst,
      z: eci.z,
    };
  }

  function normalizeTlePayload(payload, noradId) {
    const text = typeof payload === 'string' ? payload : '';
    const lines = text ? text.split(/\r?\n/).map((line) => line.trimEnd()).filter(Boolean) : [];
    const line1 = payload && (payload.tle1 || payload.TLE_LINE_1) || lines.find((line) => line.startsWith('1 '));
    const line2 = payload && (payload.tle2 || payload.TLE_LINE_2) || lines.find((line) => line.startsWith('2 '));
    const name = payload && payload.name || lines.find((line) => !line.startsWith('1 ') && !line.startsWith('2 ')) || `NORAD ${noradId}`;

    if (!line1 || !line2 || !line1.startsWith('1 ') || !line2.startsWith('2 ')) {
      throw new Error(`NORAD ${noradId} did not return a valid two-line element set.`);
    }

    return { name, line1, line2 };
  }

  /**
   * A small, renderer-owned satellite layer.  It never owns or changes the
   * caller's camera, renderer, UI, or clock.  Replacing a NORAD id only swaps
   * its satrec/path after the new TLE and path are ready.
   */
  class SatelliteTracker {
    constructor(options) {
      if (!options || !options.THREE || !options.scene) {
        throw new Error('SatelliteTracker requires { THREE, scene }.');
      }

      this.THREE = options.THREE;
      this.scene = options.scene;
      this.camera = options.camera || null;
      this.satellite = options.satellite || global.satellite;
      if (!this.satellite) {
        throw new Error('satellite.js is not loaded. Load satellite.min.js before creating SatelliteTracker.');
      }

      this.sceneScale = options.sceneScale === undefined ? 1 / EARTH_RADIUS_KM : options.sceneScale;
      this.pathSegments = Math.max(32, Math.floor(options.pathSegments || 360));
      this.timeOffsetMs = Number(options.timeOffsetMs || 0);
      // Default points at the local server-side proxy (see
      // src/visualization/satellite_tracker_server.py), which fetches the
      // TLE from the KeepTrack API (https://api.keeptrack.space). KeepTrack
      // requires an API key, so it must never be called directly from the
      // browser -- callers can still override this with a custom `tleUrl`
      // or `fetchTle` if they have their own proxy.
      this.tleUrl = options.tleUrl || ((noradId) => `/api/tle/${noradId}`);
      this.fetchTle = options.fetchTle || this._fetchTle.bind(this);
      this.onSatelliteChanged = options.onSatelliteChanged || null;
      this.onError = options.onError || null;

      this._serial = 0;
      this._abortController = null;
      this._lastOrbitSlice = null;
      this._orbitLine = null;
      this.satrec = null;
      this.noradId = null;
      this.tle = null;
      this.periodMinutes = null;

      this.ownsEarth = !options.earth;
      this.earth = options.earth || this._createEarth(options);
      this.ownsSatelliteModel = !options.satelliteModel;
      this.satelliteModel = options.satelliteModel || this._createFallbackSatelliteModel();
      this.modelOrientationOffset = options.modelOrientationOffset || new this.THREE.Quaternion();
      if (!this.satelliteModel.parent) this.scene.add(this.satelliteModel);
    }

    _createEarth(options) {
      const THREE = this.THREE;
      const earth = new THREE.Group();
      earth.name = 'KeepTrack-compatible Earth (ECI)';
      earth.userData.earthRadiusKm = EARTH_RADIUS_KM;
      earth.userData.obliquityDegrees = EARTH_OBLIQUITY_DEG;

      const material = new THREE.MeshPhongMaterial({ color: 0x1e577d, shininess: 14, specular: 0x234c6c });
      const textureUrl = options.earthTextureUrl;
      if (textureUrl) {
        new THREE.TextureLoader().load(textureUrl, (texture) => {
          if ('colorSpace' in texture && THREE.SRGBColorSpace) texture.colorSpace = THREE.SRGBColorSpace;
          material.map = texture;
          material.needsUpdate = true;
        }, undefined, () => options.onTextureError && options.onTextureError(textureUrl));
      }

      const sphere = new THREE.Mesh(
        new THREE.SphereGeometry(EARTH_RADIUS_KM * this.sceneScale, 96, 64),
        material,
      );
      earth.add(sphere);
      earth.add(new THREE.Mesh(
        new THREE.SphereGeometry(EARTH_RADIUS_KM * this.sceneScale * 1.025, 64, 48),
        new THREE.MeshBasicMaterial({ color: 0x4bbfff, transparent: true, opacity: 0.10, side: THREE.BackSide }),
      ));
      this.scene.add(earth);
      return earth;
    }

    _createFallbackSatelliteModel() {
      const THREE = this.THREE;
      const model = new THREE.Group();
      model.name = 'Satellite model (+Z forward, +Y LVLH up)';
      const busMaterial = new THREE.MeshPhongMaterial({ color: 0xd9e3e8, shininess: 80 });
      const panelMaterial = new THREE.MeshPhongMaterial({ color: 0x185491, emissive: 0x061a31, shininess: 45 });
      const bus = new THREE.Mesh(new THREE.BoxGeometry(0.038, 0.028, 0.054), busMaterial);
      const nose = new THREE.Mesh(new THREE.ConeGeometry(0.018, 0.032, 12), busMaterial);
      nose.rotation.x = Math.PI / 2;
      nose.position.z = 0.043;
      model.add(bus, nose);
      [-1, 1].forEach((side) => {
        const panel = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.004, 0.03), panelMaterial);
        panel.position.x = side * 0.075;
        model.add(panel);
      });
      return model;
    }

    _simulationDate() {
      return new Date(Date.now() + this.timeOffsetMs);
    }

    _validateNoradId(noradId) {
      const value = String(noradId).trim();
      if (!/^\d{1,9}$/.test(value) || Number(value) <= 0) {
        throw new Error('NORAD catalog number must be a positive integer with at most 9 digits.');
      }
      return value;
    }

    async _fetchTle(noradId, { signal } = {}) {
      const response = await fetch(this.tleUrl(noradId), { signal, headers: { Accept: 'text/plain, application/json' } });
      if (!response.ok) throw new Error(`TLE request for NORAD ${noradId} failed (${response.status}).`);
      const contentType = response.headers.get('content-type') || '';
      return contentType.includes('json') ? response.json() : response.text();
    }

    _minutesSinceEpoch(satrec, date) {
      return (julianDate(date) - satrec.jdsatepoch) * MINUTES_PER_DAY;
    }

    _dateAtMinutesSinceEpoch(satrec, minutes) {
      return dateFromJulianDate(satrec.jdsatepoch + minutes / MINUTES_PER_DAY);
    }

    _propagate(satrec, date) {
      const state = this.satellite.propagate(satrec, date);
      if (!state || !isFiniteVector(state.position) || !isFiniteVector(state.velocity)) {
        throw new Error('SGP4/SDP4 propagation returned no finite position and velocity.');
      }
      return state;
    }

    _eciToScene(eci) {
      // KeepTrack's projection matrix maps ECI (x, y, z) -> WebGL (x, z, -y).
      return new this.THREE.Vector3(eci.x * this.sceneScale, eci.z * this.sceneScale, -eci.y * this.sceneScale);
    }

    _buildOrbitLine(satrec, date) {
      const periodMinutes = (2 * Math.PI) / satrec.no;
      if (!Number.isFinite(periodMinutes) || periodMinutes <= 0) throw new Error('The TLE has no valid orbital period.');

      // This matches KeepTrack's orbitCruncher: full-orbit period slices,
      // with a grid-quantized start so the path does not visibly shimmer.
      const timeSlice = periodMinutes / this.pathSegments;
      const nowMinutes = this._minutesSinceEpoch(satrec, date);
      const startMinutes = Math.floor(nowMinutes / timeSlice) * timeSlice;
      const points = [];
      for (let i = 0; i <= this.pathSegments; i += 1) {
        const pointDate = this._dateAtMinutesSinceEpoch(satrec, startMinutes + i * timeSlice);
        try {
          points.push(this._eciToScene(this._propagate(satrec, pointDate).position));
        } catch {
          // Keep the GPU line valid for a decaying/invalid portion of a TLE.
          points.push(points.length ? points[points.length - 1].clone() : new this.THREE.Vector3());
        }
      }

      const geometry = new this.THREE.BufferGeometry().setFromPoints(points);
      const material = new this.THREE.LineBasicMaterial({ color: 0x55c7ff, transparent: true, opacity: 0.94 });
      const line = new this.THREE.Line(geometry, material);
      line.name = 'Selected satellite / one SGP4 orbital period';
      return { line, periodMinutes, startMinutes, timeSlice };
    }

    _replaceOrbitLine(nextLine) {
      const previous = this._orbitLine;
      this._orbitLine = nextLine;
      this.scene.add(nextLine);
      if (previous) {
        this.scene.remove(previous);
        previous.geometry.dispose();
        previous.material.dispose();
      }
    }

    _stateAt(date) {
      if (!this.satrec) throw new Error('Call updateSatellite(noradId) before requesting direction data.');
      const propagated = this._propagate(this.satrec, date);
      const gmst = this.satellite.gstime(date);
      const eciPosition = propagated.position;
      const eciVelocity = propagated.velocity;
      const ecefPosition = eciToEcef(eciPosition, gmst);
      const geodetic = this.satellite.eciToGeodetic(eciPosition, gmst);
      const scenePosition = this._eciToScene(eciPosition);
      const forward = this._eciToScene(eciVelocity).normalize();
      const up = scenePosition.clone().normalize(); // LVLH local zenith: away from Earth.
      const right = new this.THREE.Vector3().crossVectors(up, forward).normalize();
      const orthogonalUp = new this.THREE.Vector3().crossVectors(forward, right).normalize();
      const cameraViewPosition = this.camera
        ? scenePosition.clone().applyMatrix4((this.camera.updateMatrixWorld(), this.camera.matrixWorldInverse))
        : null;

      return {
        noradId: this.noradId,
        name: this.tle.name,
        timestamp: date.toISOString(),
        frame: 'TEME / satellite.js-compatible ECI',
        gmstRadians: gmst,
        eciPositionKm: toPlainVector(eciPosition),
        eciVelocityKmS: toPlainVector(eciVelocity),
        ecefPositionKm: toPlainVector(ecefPosition),
        latitudeDeg: geodetic.latitude * 180 / Math.PI,
        longitudeDeg: geodetic.longitude * 180 / Math.PI,
        altitudeKm: geodetic.height,
        sceneWorldPosition: toPlainVector(scenePosition),
        ecefScenePosition: toPlainVector(this._eciToScene(ecefPosition)),
        cameraViewPosition: cameraViewPosition ? toPlainVector(cameraViewPosition) : null,
        forward: toPlainVector(forward),
        heading: toPlainVector(forward),
        up: toPlainVector(orthogonalUp),
        right: toPlainVector(right),
      };
    }

    _applyState(state) {
      // An ECI scene leaves satellites and paths inertial.  The Earth texture
      // alone turns by +GMST around its physical north axis (+Y in Three.js).
      if (this.earth) this.earth.rotation.y = state.gmstRadians;
      const THREE = this.THREE;
      const forward = new THREE.Vector3(state.forward.x, state.forward.y, state.forward.z);
      const up = new THREE.Vector3(state.up.x, state.up.y, state.up.z);
      const right = new THREE.Vector3(state.right.x, state.right.y, state.right.z);
      const orientation = new THREE.Matrix4().makeBasis(right, up, forward);
      this.satelliteModel.position.set(state.sceneWorldPosition.x, state.sceneWorldPosition.y, state.sceneWorldPosition.z);
      this.satelliteModel.quaternion.setFromRotationMatrix(orientation).multiply(this.modelOrientationOffset);
    }

    /** Fetch a new TLE, atomically replace only the selected path/state, and return its attitude data. */
    async updateSatellite(noradId) {
      const id = this._validateNoradId(noradId);
      const serial = ++this._serial;
      if (this._abortController) this._abortController.abort();
      this._abortController = new AbortController();

      try {
        const payload = await this.fetchTle(id, { signal: this._abortController.signal });
        if (serial !== this._serial) throw asAbortError();
        const tle = normalizeTlePayload(payload, id);
        const satrec = this.satellite.twoline2satrec(tle.line1, tle.line2);
        const now = this._simulationDate();
        const candidatePath = this._buildOrbitLine(satrec, now);
        if (serial !== this._serial) throw asAbortError();

        // Do not reset the camera, Earth object, time offset, or caller UI here.
        this.noradId = id;
        this.tle = tle;
        this.satrec = satrec;
        this.periodMinutes = candidatePath.periodMinutes;
        this._lastOrbitSlice = candidatePath.startMinutes;
        this._replaceOrbitLine(candidatePath.line);
        const direction = this._stateAt(now);
        this._applyState(direction);
        if (this.onSatelliteChanged) this.onSatelliteChanged(direction);
        return direction;
      } catch (error) {
        if (error.name !== 'AbortError' && this.onError) this.onError(error);
        throw error;
      }
    }

    /** Update position/orientation for the current calibrated time; render remains caller-owned. */
    tick(date = this._simulationDate()) {
      if (!this.satrec) return null;
      const state = this._stateAt(date);
      const nowMinutes = this._minutesSinceEpoch(this.satrec, date);
      const timeSlice = this.periodMinutes / this.pathSegments;
      const currentSlice = Math.floor(nowMinutes / timeSlice) * timeSlice;
      if (currentSlice !== this._lastOrbitSlice) {
        const replacement = this._buildOrbitLine(this.satrec, date);
        this._lastOrbitSlice = replacement.startMinutes;
        this._replaceOrbitLine(replacement.line);
      }
      this._applyState(state);
      return state;
    }

    /** Return the requested ECI, ECEF, LLA, scene, and LVLH/prograde attitude fields. */
    getSatelliteDirection(date = this._simulationDate()) {
      return this._stateAt(date);
    }

    setTimeOffsetMs(offsetMs) {
      if (!Number.isFinite(Number(offsetMs))) throw new Error('time offset must be a finite number of milliseconds.');
      this.timeOffsetMs = Number(offsetMs);
      return this.timeOffsetMs;
    }

    /**
     * Explicit opt-in initial framing based on KeepTrack's selected-satellite
     * FOV (0.34 rad).  updateSatellite() intentionally never calls this.
     */
    frameSelectedWithKeepTrackDefaults() {
      if (!this.camera || !this.satrec) return null;
      const state = this.getSatelliteDirection();
      const THREE = this.THREE;
      const target = new THREE.Vector3(state.sceneWorldPosition.x, state.sceneWorldPosition.y, state.sceneWorldPosition.z);
      const up = new THREE.Vector3(state.up.x, state.up.y, state.up.z);
      const forward = new THREE.Vector3(state.forward.x, state.forward.y, state.forward.z);
      this.camera.fov = KEEPTRACK_CAMERA_DEFAULTS.selectedSatelliteFovRadians * 180 / Math.PI;
      this.camera.position.copy(target).addScaledVector(forward, -0.18).addScaledVector(up, 0.05);
      this.camera.up.copy(up);
      this.camera.lookAt(target);
      this.camera.updateProjectionMatrix();
      return state;
    }

    dispose() {
      if (this._abortController) this._abortController.abort();
      if (this._orbitLine) {
        this.scene.remove(this._orbitLine);
        this._orbitLine.geometry.dispose();
        this._orbitLine.material.dispose();
      }
      if (this.ownsSatelliteModel && this.satelliteModel.parent) this.satelliteModel.parent.remove(this.satelliteModel);
      if (this.ownsEarth && this.earth.parent) this.earth.parent.remove(this.earth);
    }
  }

  global.KeepTrackSatelliteTracker = {
    EARTH_RADIUS_KM,
    EARTH_OBLIQUITY_DEG,
    KEEPTRACK_CAMERA_DEFAULTS,
    eciToEcef,
    SatelliteTracker,
  };
})(window);
