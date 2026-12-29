!> Restart file ("Continue simulation"): complete state of the computation at a given time, read back after the
!> construction of the model from the SAME input.bin to continue the computation (extended end time). Written: nodal
!> kinematics, masses (SPH created by erosion), state of each block (stresses, state variables, SDVs of the VUMATs,
!> eroded elements, hourglass, distortion, SPH, phase-field...), cohesive interfaces, state of the contacts (friction),
!> rigid bodies, SPH contacts, history sets and variables of the time loop. The contact search caches are not written:
!> surfaces rebuilt and full search at the first step.
!>
!> Format (stream, native order): 'COBRARST', version, nnode, nelem, nblock, time, scalars (NSC), then the arrays
!> (allocated flag, rank, dimensions, values), and 'COBRAEND' at the end of the file (complete file). Two alternating
!> files (restart_1.bin / restart_2.bin): an interrupted write always leaves the previous one valid.
module cobra_restart
   use cobra_kinds
   use cobra_model
   use cobra_contact
   use cobra_cohesive
   use cobra_remesh, only: rm_restart_write, rm_restart_read
   implicit none
   private
   public :: restart_write, restart_read, NSC

   character(len=8), parameter :: RMAG = 'COBRARST', REND = 'COBRAEND'
   integer, parameter :: RVER = 2
   integer, parameter :: NSC = 32  !< scalars of the time loop (solver)

   !> Generic writing of an (optionally allocated) array.
   interface wa
      module procedure wa_d1, wa_d2, wa_s1, wa_s2, wa_i1, wa_i2, wa_l2
   end interface wa
   !> Generic reading of an array written by wa (allocated as needed).
   interface ra
      module procedure ra_d1, ra_d2, ra_s1, ra_s2, ra_i1, ra_i2, ra_l2
   end interface ra

contains

   !> Write the restart file fname: state of the model m at time t and the solver scalars sc.
   subroutine restart_write(m, fname, t, sc)
      type(model_t), intent(in) :: m
      character(len=*), intent(in) :: fname
      real(dp), intent(in) :: t, sc(NSC)
      integer :: u, ib, i
      open(newunit=u, file=fname, access='stream', form='unformatted', status='replace', action='write')
      write(u) RMAG, int(RVER, ip), int(m%nnode, ip), int(m%nelem, ip), int(m%nblock, ip), t
      write(u) sc
      ! model
      call wa(u, m%u); call wa(u, m%v); call wa(u, m%a); call wa(u, m%fint); call wa(u, m%fext)
      call wa(u, m%mass); call wa(u, m%inv_mass); call wa(u, m%mass_aug); call wa(u, m%invm)
      call wa(u, m%bcfix); call wa(u, m%cinv); call wa(u, m%prad); call wa(u, m%pf_d)
      write(u) int(m%ncoh_failed, ip), int(m%neroded, ip), int(m%xstamp, ip), m%ecoh, m%dt_coh, m%wext, m%dtn
      ! blocks
      do ib = 1, m%nblock
         associate (b => m%blocks(ib))
            write(u) int(b%nel, ip), int(b%nact, ip), b%eint_b, b%ehg_b, int(b%nego, ip), &
                     merge(1_ip, 0_ip, b%wego), merge(1_ip, 0_ip, b%wsdv), merge(1_ip, 0_ip, b%wnan), &
                     b%sph_skin, int(b%sph_age, ip), int(b%sph_nbuild, ip), int(b%sph_nspawn, ip), &
                     int(b%sph_nlive, ip), merge(1_ip, 0_ip, b%pf_chg), b%rigid_dt
            call wa(u, b%conn); call wa(u, b%orig); call wa(u, b%pos); call wa(u, b%vol0)
            call wa(u, b%stress); call wa(u, b%statev); call wa(u, b%active)
            call wa(u, b%edt0); call wa(u, b%edt); call wa(u, b%lec); call wa(u, b%jr); call wa(u, b%dt_jc0)
            call wa(u, b%uax); call wa(u, b%hgf); call wa(u, b%hgr); call wa(u, b%hgr6); call wa(u, b%hgd)
            call wa(u, b%kdo); call wa(u, b%hgo)
            call wa(u, b%sdv); call wa(u, b%uen); call wa(u, b%fold); call wa(u, b%uold); call wa(u, b%mwv)
            call wa(u, b%sph_h); call wa(u, b%sph_j); call wa(u, b%sph_f); call wa(u, b%sph_l)
            call wa(u, b%sph_fail); call wa(u, b%sph_np); call wa(u, b%sph_nl); call wa(u, b%sph_xr)
            call wa(u, b%sph_hr); call wa(u, b%sph_gw); call wa(u, b%sph_jref); call wa(u, b%ero_st)
            call wa(u, b%sph_gsrc); call wa(u, b%sph_gmask); call wa(u, b%was_on); call wa(u, b%thr)
            call wa(u, b%pf_dp); call wa(u, b%pf_sd); call wa(u, b%pf_h); call wa(u, b%pf_de)
            call wa(u, b%pf_gp); call wa(u, b%pf_was); call wa(u, b%pf_fte)
            if (associated(b%gp)) then  ! C3D8: state of the integration points
               write(u) merge(1_ip, 0_ip, b%gp%wsdv), merge(1_ip, 0_ip, b%gp%wnan)
               call wa(u, b%gp%stress); call wa(u, b%gp%statev); call wa(u, b%gp%active); call wa(u, b%gp%uax)
               call wa(u, b%gp%sdv); call wa(u, b%gp%uen); call wa(u, b%gp%fold); call wa(u, b%gp%uold)
               call wa(u, b%gp%pf_de)
            end if
         end associate
      end do
      call rm_restart_write(m, u)  ! local remeshing (topology, boundary conditions...)
      ! cohesive interfaces
      write(u) int(m%ncoh, ip)
      do i = 1, m%ncoh
         write(u) int(m%cohs(i)%nfailed, ip)
         call wa(u, m%cohs(i)%g0); call wa(u, m%cohs(i)%D)
         call wa(u, m%cohs(i)%dold); call wa(u, m%cohs(i)%told)
         if (m%cohs(i)%kvar) then
            call wa(u, m%cohs(i)%kj); call wa(u, m%cohs(i)%sof); call wa(u, m%cohs(i)%ktar)
         end if
         if (m%cohs(i)%ron) call wa(u, m%cohs(i)%rf)
      end do
      ! contacts: state per slave node (friction, nodes released from the cohesive interfaces)
      write(u) int(m%ncont, ip)
      do i = 1, m%ncont
         associate (c => m%contacts(i))
            write(u) int(c%ns, ip), int(c%coh_nf, ip), int(c%nfree, ip), merge(1_ip, 0_ip, c%fw_on), &
                     int(c%nrel_max, ip)
            call wa(u, c%ft); call wa(u, c%fw); call wa(u, c%nactive); call wa(u, c%cstate)
            call wa(u, c%freel)
         end associate
      end do
      ! rigid bodies
      write(u) int(m%nrb, ip)
      do i = 1, m%nrb
         associate (r => m%rbs(i))
            write(u) r%mass, r%c, r%vc, r%w, r%L, merge(1_ip, 0_ip, r%init)
            call wa(u, r%xold); call wa(u, r%vlast)
         end associate
      end do
      ! contacts between SPH particles
      write(u) int(m%npc, ip)
      do i = 1, m%npc
         associate (p => m%pcs(i))
            write(u) int(p%np, ip), p%margin, p%skin, int(p%nact, ip), int(p%nbuild, ip)
            call wa(u, p%pi); call wa(u, p%pj); call wa(u, p%fp); call wa(u, p%na); call wa(u, p%nb)
            call wa(u, p%xa); call wa(u, p%xb); call wa(u, p%ra); call wa(u, p%rb)
         end associate
      end do
      ! history sets
      write(u) int(m%nhs, ip)
      do i = 1, m%nhs
         write(u) m%hsets(i)%tnext
      end do
      write(u) REND
      close(u)
   end subroutine restart_write

   !> Read a restart file into the built model (setup_model done); returns the time and the scalars of the solver. Stops
   !> if the file does not match the model.
   subroutine restart_read(m, fname, t, sc)
      type(model_t), intent(inout) :: m
      character(len=*), intent(in) :: fname
      real(dp), intent(out) :: t, sc(NSC)
      integer :: u, ib, i, ios
      integer(ip) :: ver, nn, ne, nb, k, i5(5), nego(4), fl(6), kk(4), nl_(1)
      character(len=8) :: mag
      integer(ip) :: iw
      open(newunit=u, file=fname, access='stream', form='unformatted', status='old', action='read', iostat=ios)
      if (ios /= 0) then
         write(*, '(a)') 'ERROR: restart file not found: '//trim(fname)
         error stop 1
      end if
      read(u) mag, ver, nn, ne, nb, t
      if (mag /= RMAG .or. ver /= RVER) call bad('not a Cobra restart file (or other version)')
      if (nn /= m%nnode .or. ne /= m%nelem .or. nb /= m%nblock) &
         call bad('the restart file does not match the model (nodes / elements / blocks)')
      read(u) sc
      call ra(u, m%u); call ra(u, m%v); call ra(u, m%a); call ra(u, m%fint); call ra(u, m%fext)
      call ra(u, m%mass); call ra(u, m%inv_mass); call ra(u, m%mass_aug); call ra(u, m%invm)
      call ra(u, m%bcfix); call ra(u, m%cinv); call ra(u, m%prad); call ra(u, m%pf_d)
      read(u) i5(1:3), m%ecoh, m%dt_coh, m%wext, m%dtn
      m%ncoh_failed = i5(1); m%neroded = i5(2); m%xstamp = i5(3)
      do ib = 1, m%nblock
         associate (b => m%blocks(ib))
            read(u) k, i5(1), b%eint_b, b%ehg_b, nego, fl, b%sph_skin, kk, nl_, b%rigid_dt
            if (k /= b%nel) call bad('block sizes differ')
            b%nact = i5(1); b%nego = nego
            b%wego = fl(1:4) /= 0; b%wsdv = fl(5) /= 0; b%wnan = fl(6) /= 0
            b%sph_age = kk(1); b%sph_nbuild = kk(2); b%sph_nspawn = kk(3); b%sph_nlive = kk(4)
            b%pf_chg = nl_(1) /= 0
            call ra(u, b%conn); call ra(u, b%orig); call ra(u, b%pos); call ra(u, b%vol0)
            call ra(u, b%stress); call ra(u, b%statev); call ra(u, b%active)
            call ra(u, b%edt0); call ra(u, b%edt); call ra(u, b%lec); call ra(u, b%jr); call ra(u, b%dt_jc0)
            call ra(u, b%uax); call ra(u, b%hgf); call ra(u, b%hgr); call ra(u, b%hgr6); call ra(u, b%hgd)
            call ra(u, b%kdo); call ra(u, b%hgo)
            call ra(u, b%sdv); call ra(u, b%uen); call ra(u, b%fold); call ra(u, b%uold); call ra(u, b%mwv)
            call ra(u, b%sph_h); call ra(u, b%sph_j); call ra(u, b%sph_f); call ra(u, b%sph_l)
            call ra(u, b%sph_fail); call ra(u, b%sph_np); call ra(u, b%sph_nl); call ra(u, b%sph_xr)
            call ra(u, b%sph_hr); call ra(u, b%sph_gw); call ra(u, b%sph_jref); call ra(u, b%ero_st)
            call ra(u, b%sph_gsrc); call ra(u, b%sph_gmask); call ra(u, b%was_on); call ra(u, b%thr)
            call ra(u, b%pf_dp); call ra(u, b%pf_sd); call ra(u, b%pf_h); call ra(u, b%pf_de)
            call ra(u, b%pf_gp); call ra(u, b%pf_was); call ra(u, b%pf_fte)
            if (associated(b%gp)) then  ! C3D8: state of the integration points
               read(u) fl(1:2)
               b%gp%wsdv = fl(1) /= 0; b%gp%wnan = fl(2) /= 0
               call ra(u, b%gp%stress); call ra(u, b%gp%statev); call ra(u, b%gp%active); call ra(u, b%gp%uax)
               call ra(u, b%gp%sdv); call ra(u, b%gp%uen); call ra(u, b%gp%fold); call ra(u, b%gp%uold)
               call ra(u, b%gp%pf_de)
            end if
         end associate
      end do
      call rm_restart_read(m, u)  ! local remeshing
      read(u) k
      if (k /= m%ncoh) call bad('number of cohesive interfaces differs')
      do i = 1, m%ncoh
         read(u) k; m%cohs(i)%nfailed = k
         call ra(u, m%cohs(i)%g0); call ra(u, m%cohs(i)%D)
         call ra(u, m%cohs(i)%dold); call ra(u, m%cohs(i)%told)
         if (m%cohs(i)%kvar) then
            call ra(u, m%cohs(i)%kj); call ra(u, m%cohs(i)%sof); call ra(u, m%cohs(i)%ktar)
         end if
         if (m%cohs(i)%ron) call ra(u, m%cohs(i)%rf)
      end do
      read(u) k
      if (k /= m%ncont) call bad('number of contact pairs differs')
      ! contact surfaces rebuilt from the active elements read back (full search at the 1st step)
      if (m%ncont > 0) call rebuild_contacts(m)
      do i = 1, m%ncont
         associate (c => m%contacts(i))
            read(u) i5
            if (i5(1) == c%ns) then  ! same slave surface: state per node restored
               c%coh_nf = i5(2); c%nfree = i5(3); c%fw_on = i5(4) /= 0; c%nrel_max = i5(5)
               call ra(u, c%ft); call ra(u, c%fw); call ra(u, c%nactive); call ra(u, c%cstate)
               call ra(u, c%freel)
               if (allocated(c%freel)) then
                  if (allocated(c%newf)) deallocate(c%newf)
                  allocate(c%newf(size(c%freel)))
               end if
               c%nnewf = 0; c%ncand = -1
            else  ! different surface: state per node reset
               call skip(u, 5)
               write(*, '(a,i0,a)') '  restart: contact pair ', i, ': slave surface rebuilt, friction history reset'
            end if
         end associate
      end do
      read(u) k
      if (k /= m%nrb) call bad('number of rigid bodies differs')
      do i = 1, m%nrb
         associate (r => m%rbs(i))
            read(u) r%mass, r%c, r%vc, r%w, r%L, iw
            r%init = iw /= 0
            call ra(u, r%xold); call ra(u, r%vlast)
         end associate
      end do
      read(u) k
      if (k /= m%npc) call bad('number of SPH particle contacts differs')
      do i = 1, m%npc
         associate (p => m%pcs(i))
            read(u) k, p%margin, p%skin, kk(1:2)
            p%np = k; p%nact = kk(1); p%nbuild = kk(2)
            call ra(u, p%pi); call ra(u, p%pj); call ra(u, p%fp); call ra(u, p%na); call ra(u, p%nb)
            call ra(u, p%xa); call ra(u, p%xb); call ra(u, p%ra); call ra(u, p%rb)
         end associate
      end do
      read(u) k
      if (k /= m%nhs) call bad('number of history sets differs')
      do i = 1, m%nhs
         read(u) m%hsets(i)%tnext
      end do
      read(u, iostat=ios) mag
      if (ios /= 0 .or. mag /= REND) call bad('incomplete restart file (job stopped while writing it)')
      close(u)
      m%cfull_now = .true.; m%cforce = .true.
   contains
      !> Stop with a message: restart file not matching the model.
      subroutine bad(msg)
         character(len=*), intent(in) :: msg
         write(*, '(a)') 'ERROR: restart: '//msg//' ('//trim(fname)//')'
         error stop 1
      end subroutine bad
   end subroutine restart_read

   !> Contact surfaces from the active elements (same treatment as after an erosion, for all the sides).
   subroutine rebuild_contacts(m)
      use cobra_interaction, only: contacts_rebuild
      type(model_t), intent(inout), target :: m
      integer :: ib
      do ib = 1, m%nblock
         m%blocks(ib)%nact = -1  ! all the blocks considered as modified
      end do
      call contacts_rebuild(m)
   end subroutine rebuild_contacts

   !> Skip n arrays written by wa (flag, rank, dimensions, values of any type: the size in bytes is deduced from the
   !> written type code).
   subroutine skip(u, n)
      integer, intent(in) :: u, n
      integer(ip) :: on, rk, tcode, sh(2)
      integer(i8) :: cnt, pos
      integer :: j, ib
      do j = 1, n
         read(u) on
         if (on == 0) cycle
         read(u) tcode, rk
         read(u) sh(1:rk)
         cnt = 1
         do ib = 1, rk
            cnt = cnt*int(sh(ib), i8)
         end do
         inquire(unit=u, pos=pos)
         read(u, pos=pos + cnt*int(tcode, i8))
      end do
   end subroutine skip

   ! ---------------------------------------------------------------- writing / reading of arrays
   ! record: allocated (0/1) [, bytes per value, rank, dimensions, values]
   subroutine wa_d1(u, a)
      integer, intent(in) :: u
      real(dp), allocatable, intent(in) :: a(:)
      if (.not. allocated(a)) then; write(u) 0_ip; return; end if
      write(u) 1_ip, 8_ip, 1_ip, int(size(a), ip); write(u) a
   end subroutine wa_d1
   !> Write a real(dp) rank-2 array.
   subroutine wa_d2(u, a)
      integer, intent(in) :: u
      real(dp), allocatable, intent(in) :: a(:, :)
      if (.not. allocated(a)) then; write(u) 0_ip; return; end if
      write(u) 1_ip, 8_ip, 2_ip, int(size(a, 1), ip), int(size(a, 2), ip); write(u) a
   end subroutine wa_d2
   !> Write a real(sp) rank-1 array.
   subroutine wa_s1(u, a)
      integer, intent(in) :: u
      real(sp), allocatable, intent(in) :: a(:)
      if (.not. allocated(a)) then; write(u) 0_ip; return; end if
      write(u) 1_ip, 4_ip, 1_ip, int(size(a), ip); write(u) a
   end subroutine wa_s1
   !> Write a real(sp) rank-2 array.
   subroutine wa_s2(u, a)
      integer, intent(in) :: u
      real(sp), allocatable, intent(in) :: a(:, :)
      if (.not. allocated(a)) then; write(u) 0_ip; return; end if
      write(u) 1_ip, 4_ip, 2_ip, int(size(a, 1), ip), int(size(a, 2), ip); write(u) a
   end subroutine wa_s2
   !> Write an integer rank-1 array.
   subroutine wa_i1(u, a)
      integer, intent(in) :: u
      integer(ip), allocatable, intent(in) :: a(:)
      if (.not. allocated(a)) then; write(u) 0_ip; return; end if
      write(u) 1_ip, 4_ip, 1_ip, int(size(a), ip); write(u) a
   end subroutine wa_i1
   !> Write an integer rank-2 array.
   subroutine wa_i2(u, a)
      integer, intent(in) :: u
      integer(ip), allocatable, intent(in) :: a(:, :)
      if (.not. allocated(a)) then; write(u) 0_ip; return; end if
      write(u) 1_ip, 4_ip, 2_ip, int(size(a, 1), ip), int(size(a, 2), ip); write(u) a
   end subroutine wa_i2
   !> Write a logical rank-2 array.
   subroutine wa_l2(u, a)
      integer, intent(in) :: u
      logical, allocatable, intent(in) :: a(:, :)
      if (.not. allocated(a)) then; write(u) 0_ip; return; end if
      write(u) 1_ip, 4_ip, 2_ip, int(size(a, 1), ip), int(size(a, 2), ip); write(u) merge(1_ip, 0_ip, a)
   end subroutine wa_l2

   !> Header of an array read back: dimensions (expected rank rk); false if the array was not written.
   logical function rhead(u, rk, sh) result(on)
      integer, intent(in) :: u, rk
      integer(ip), intent(out) :: sh(2)
      integer(ip) :: f, bytes, r
      read(u) f
      on = f /= 0
      sh = 0
      if (.not. on) return
      read(u) bytes, r
      if (r /= rk) then
         write(*, '(a)') 'ERROR: restart: corrupted file (array rank)'
         error stop 1
      end if
      read(u) sh(1:rk)
   end function rhead

   !> Read a real(dp) rank-1 array.
   subroutine ra_d1(u, a)
      integer, intent(in) :: u
      real(dp), allocatable, intent(inout) :: a(:)
      integer(ip) :: sh(2)
      if (.not. rhead(u, 1, sh)) return
      if (allocated(a)) then
         if (size(a) /= sh(1) .or. lbound(a, 1) /= 1) deallocate(a)
      end if
      if (.not. allocated(a)) allocate(a(sh(1)))
      read(u) a
   end subroutine ra_d1
   !> Read a real(dp) rank-2 array.
   subroutine ra_d2(u, a)
      integer, intent(in) :: u
      real(dp), allocatable, intent(inout) :: a(:, :)
      integer(ip) :: sh(2)
      if (.not. rhead(u, 2, sh)) return
      if (allocated(a)) then
         if (any(shape(a) /= sh)) deallocate(a)
      end if
      if (.not. allocated(a)) allocate(a(sh(1), sh(2)))
      read(u) a
   end subroutine ra_d2
   !> Read a real(sp) rank-1 array.
   subroutine ra_s1(u, a)
      integer, intent(in) :: u
      real(sp), allocatable, intent(inout) :: a(:)
      integer(ip) :: sh(2)
      if (.not. rhead(u, 1, sh)) return
      if (allocated(a)) then
         if (size(a) /= sh(1)) deallocate(a)
      end if
      if (.not. allocated(a)) allocate(a(sh(1)))
      read(u) a
   end subroutine ra_s1
   !> Read a real(sp) rank-2 array.
   subroutine ra_s2(u, a)
      integer, intent(in) :: u
      real(sp), allocatable, intent(inout) :: a(:, :)
      integer(ip) :: sh(2)
      if (.not. rhead(u, 2, sh)) return
      if (allocated(a)) then
         if (any(shape(a) /= sh)) deallocate(a)
      end if
      if (.not. allocated(a)) allocate(a(sh(1), sh(2)))
      read(u) a
   end subroutine ra_s2
   !> Read an integer rank-1 array.
   subroutine ra_i1(u, a)
      integer, intent(in) :: u
      integer(ip), allocatable, intent(inout) :: a(:)
      integer(ip) :: sh(2)
      if (.not. rhead(u, 1, sh)) return
      if (allocated(a)) then
         if (size(a) /= sh(1)) deallocate(a)
      end if
      if (.not. allocated(a)) allocate(a(sh(1)))
      read(u) a
   end subroutine ra_i1
   !> Read an integer rank-2 array.
   subroutine ra_i2(u, a)
      integer, intent(in) :: u
      integer(ip), allocatable, intent(inout) :: a(:, :)
      integer(ip) :: sh(2)
      if (.not. rhead(u, 2, sh)) return
      if (allocated(a)) then
         if (any(shape(a) /= sh)) deallocate(a)
      end if
      if (.not. allocated(a)) allocate(a(sh(1), sh(2)))
      read(u) a
   end subroutine ra_i2
   !> Read a logical rank-2 array.
   subroutine ra_l2(u, a)
      integer, intent(in) :: u
      logical, allocatable, intent(inout) :: a(:, :)
      integer(ip) :: sh(2)
      integer(ip), allocatable :: w(:, :)
      if (.not. rhead(u, 2, sh)) return
      if (allocated(a)) then
         if (any(shape(a) /= sh)) deallocate(a)
      end if
      if (.not. allocated(a)) allocate(a(sh(1), sh(2)))
      allocate(w(sh(1), sh(2)))
      read(u) w
      a = w /= 0
   end subroutine ra_l2

end module cobra_restart
