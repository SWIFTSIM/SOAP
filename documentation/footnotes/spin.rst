**The spin parameter** is computed following `Bullock et al. (2001) <https://ui.adsabs.harvard.edu/abs/2001ApJ...555..240B>`__:

.. math::

   \lambda{} = \frac{|\vec{L}_{\rm{}tot}|}{\sqrt{2}M v_{\rm{}circ}(R) R},

where :math:`\vec{L}_{\rm{}tot}` is the total angular momentum
of all particles within radius :math:`R`, :math:`M` their
total mass, and :math:`v_{\rm{}circ}(R) = \sqrt{GM/R}` the
circular velocity at :math:`R`. The angular momentum is
computed relative to the halo centre and the total centre
of mass velocity. For spherical overdensities :math:`R` is
the SO radius, so that
:math:`\lambda{} = |\vec{L}_{\rm{}tot}| / \sqrt{2GM^3R}`.
Since subhalos do not have a natural
radius associated with them, we use the radius
where the softened :math:`v_{\rm{}max}` is reached, in which case
:math:`v_{\rm{}circ}(R) = v_{\rm{}max}`.
